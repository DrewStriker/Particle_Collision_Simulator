using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using UnityEngine;

[StructLayout(LayoutKind.Sequential)]
public struct GpuParticleData
{
    public Vector2 position;
    public Vector2 velocity;
    public float radius;
    public float mass;
}

public struct NeighborTransferStats
{
    public int TotalCandidateEntries;
    public double BuildRepresentationMs;
    public double UploadToGpuMs;
}

public class GpuNeighborBufferBuilder : IDisposable
{
    private int[] _neighborStart = Array.Empty<int>();
    private int[] _neighborCount = Array.Empty<int>();
    private readonly List<int> _candidateNeighborsList = new List<int>(4096);
    private int[] _candidateNeighborsArray = Array.Empty<int>();
    private int[] _collisionFlagsHost = Array.Empty<int>();
    private GpuParticleData[] _gpuParticlesHost = Array.Empty<GpuParticleData>();

    private ComputeBuffer _particlesBuffer;
    private ComputeBuffer _neighborStartBuffer;
    private ComputeBuffer _neighborCountBuffer;
    private ComputeBuffer _candidateNeighborsBuffer;
    private ComputeBuffer _collisionFlagsBuffer;

    private int _allocatedParticleCapacity;
    private int _allocatedCandidateCapacity;

    public ComputeBuffer ParticlesBuffer => _particlesBuffer;
    public ComputeBuffer NeighborStartBuffer => _neighborStartBuffer;
    public ComputeBuffer NeighborCountBuffer => _neighborCountBuffer;
    public ComputeBuffer CandidateNeighborsBuffer => _candidateNeighborsBuffer;
    public ComputeBuffer CollisionFlagsBuffer => _collisionFlagsBuffer;
    public int[] NeighborStartHost => _neighborStart;
    public int[] NeighborCountHost => _neighborCount;
    public int[] CandidateNeighborsHost => _candidateNeighborsArray;

    public int TotalCandidateEntries => _candidateNeighborsList.Count;
    public int[] CollisionFlagsHost => _collisionFlagsHost;

    public NeighborTransferStats BuildAndUpload(
        Particle[] particles,
        SimulationArena arena,
        float cellSize,
        List<int>[] cells,
        int cols,
        int rows)
    {
        NeighborTransferStats stats = new NeighborTransferStats();
        int count = particles?.Length ?? 0;

        if (count == 0 || cells == null || cols <= 0 || rows <= 0)
        {
            _candidateNeighborsList.Clear();
            return stats;
        }

        Stopwatch buildSw = Stopwatch.StartNew();

        EnsureCpuArrays(count);
        _candidateNeighborsList.Clear();

        float safeCellSize = Mathf.Max(0.001f, cellSize);

        for (int i = 0; i < count; i++)
        {
            Particle pA = particles[i];
            _gpuParticlesHost[i] = new GpuParticleData
            {
                position = pA.position,
                velocity = pA.velocity,
                radius = pA.radius,
                mass = pA.mass
            };

            int cx = Mathf.Clamp(Mathf.FloorToInt((pA.position.x - arena.minBounds.x) / safeCellSize), 0, cols - 1);
            int cy = Mathf.Clamp(Mathf.FloorToInt((pA.position.y - arena.minBounds.y) / safeCellSize), 0, rows - 1);

            int minX = Mathf.Max(0, cx - 1);
            int maxX = Mathf.Min(cols - 1, cx + 1);
            int minY = Mathf.Max(0, cy - 1);
            int maxY = Mathf.Min(rows - 1, cy + 1);

            int startIdx = _candidateNeighborsList.Count;
            int addedForParticle = 0;

            for (int ny = minY; ny <= maxY; ny++)
            {
                int rowOffset = ny * cols;
                for (int nx = minX; nx <= maxX; nx++)
                {
                    List<int> bucket = cells[rowOffset + nx];
                    for (int k = 0; k < bucket.Count; k++)
                    {
                        int j = bucket[k];
                        if (j <= i)
                            continue;

                        _candidateNeighborsList.Add(j);
                        addedForParticle++;
                    }
                }
            }

            _neighborStart[i] = startIdx;
            _neighborCount[i] = addedForParticle;
        }

        int totalCandidates = _candidateNeighborsList.Count;
        EnsureCandidateArrays(totalCandidates);

        if (totalCandidates > 0)
        {
            _candidateNeighborsList.CopyTo(0, _candidateNeighborsArray, 0, totalCandidates);
            Array.Clear(_collisionFlagsHost, 0, totalCandidates);
        }

        buildSw.Stop();
        stats.BuildRepresentationMs = buildSw.Elapsed.TotalMilliseconds;
        stats.TotalCandidateEntries = totalCandidates;

        Stopwatch uploadSw = Stopwatch.StartNew();
        EnsureGpuBuffers(count, Mathf.Max(1, totalCandidates));

        _particlesBuffer.SetData(_gpuParticlesHost, 0, 0, count);
        _neighborStartBuffer.SetData(_neighborStart, 0, 0, count);
        _neighborCountBuffer.SetData(_neighborCount, 0, 0, count);

        if (totalCandidates > 0)
        {
            _candidateNeighborsBuffer.SetData(_candidateNeighborsArray, 0, 0, totalCandidates);
            _collisionFlagsBuffer.SetData(_collisionFlagsHost, 0, 0, totalCandidates);
        }

        uploadSw.Stop();
        stats.UploadToGpuMs = uploadSw.Elapsed.TotalMilliseconds;

        return stats;
    }

    private void EnsureCpuArrays(int particleCount)
    {
        if (_neighborStart.Length < particleCount)
        {
            _neighborStart = new int[particleCount];
            _neighborCount = new int[particleCount];
            _gpuParticlesHost = new GpuParticleData[particleCount];
        }
    }

    private void EnsureCandidateArrays(int candidateCount)
    {
        if (_candidateNeighborsArray.Length < candidateCount)
        {
            int newSize = Mathf.NextPowerOfTwo(Mathf.Max(64, candidateCount));
            _candidateNeighborsArray = new int[newSize];
            _collisionFlagsHost = new int[newSize];
        }
    }

    private void EnsureGpuBuffers(int particleCount, int candidateCapacity)
    {
        if (_allocatedParticleCapacity < particleCount || _particlesBuffer == null)
        {
            ReleaseParticleBuffers();
            int newCap = Mathf.NextPowerOfTwo(Mathf.Max(64, particleCount));
            int strideGpuParticle = Marshal.SizeOf(typeof(GpuParticleData)); // 24 bytes (Vector2 + Vector2 + float + float)

            _particlesBuffer = new ComputeBuffer(newCap, strideGpuParticle);
            _neighborStartBuffer = new ComputeBuffer(newCap, sizeof(int));
            _neighborCountBuffer = new ComputeBuffer(newCap, sizeof(int));
            _allocatedParticleCapacity = newCap;
        }

        if (_allocatedCandidateCapacity < candidateCapacity || _candidateNeighborsBuffer == null)
        {
            ReleaseCandidateBuffers();
            int newCandCap = Mathf.NextPowerOfTwo(Mathf.Max(256, candidateCapacity));

            _candidateNeighborsBuffer = new ComputeBuffer(newCandCap, sizeof(int));
            _collisionFlagsBuffer = new ComputeBuffer(newCandCap, sizeof(int));
            _allocatedCandidateCapacity = newCandCap;
        }
    }

    private void ReleaseParticleBuffers()
    {
        _particlesBuffer?.Release();
        _particlesBuffer = null;

        _neighborStartBuffer?.Release();
        _neighborStartBuffer = null;

        _neighborCountBuffer?.Release();
        _neighborCountBuffer = null;

        _allocatedParticleCapacity = 0;
    }

    private void ReleaseCandidateBuffers()
    {
        _candidateNeighborsBuffer?.Release();
        _candidateNeighborsBuffer = null;

        _collisionFlagsBuffer?.Release();
        _collisionFlagsBuffer = null;

        _allocatedCandidateCapacity = 0;
    }

    public void Dispose()
    {
        ReleaseParticleBuffers();
        ReleaseCandidateBuffers();
    }
}