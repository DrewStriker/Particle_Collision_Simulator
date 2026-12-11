using System;
using System.Diagnostics;
using UnityEngine;

public struct GpuExecutionStats
{
    public int CollisionCount;
    public double ComputeShaderMs;
    public double DownloadFromGpuMs;
    public double PostProcessResolutionMs;
    public double TotalGpuPipelineMs => ComputeShaderMs + DownloadFromGpuMs + PostProcessResolutionMs;
}

public class GpuCollisionDispatcher
{
    private readonly ComputeShader _computeShader;
    private readonly int _kernelIndex;
    private readonly float _restitution;

    private int[] _readbackFlags = Array.Empty<int>();

    public GpuCollisionDispatcher(ComputeShader computeShader, float restitution = 1.0f)
    {
        _computeShader = computeShader;
        _restitution = Mathf.Clamp01(restitution);

        if (_computeShader != null)
        {
            _kernelIndex = _computeShader.FindKernel("DetectCollisions");
        }
        else
        {
            _kernelIndex = -1;
        }
    }

    public bool IsReady => _computeShader != null && _kernelIndex >= 0;

    public GpuExecutionStats DetectAndResolve(
        Particle[] particles,
        SimulationArena arena,
        GpuNeighborBufferBuilder neighborBuilder,
        bool[] collidingFlags = null)
    {
        GpuExecutionStats stats = new GpuExecutionStats();

        if (!IsReady || particles == null || particles.Length < 2 || neighborBuilder == null)
            return stats;

        int particleCount = particles.Length;
        int candidateCount = neighborBuilder.TotalCandidateEntries;

        if (collidingFlags != null && collidingFlags.Length == particleCount)
        {
            Array.Clear(collidingFlags, 0, particleCount);
        }

        if (candidateCount <= 0)
            return stats;

        // 1. Execução do Compute Shader na GPU
        Stopwatch dispatchSw = Stopwatch.StartNew();

        _computeShader.SetInt("_ParticleCount", particleCount);
        _computeShader.SetBuffer(_kernelIndex, "_Particles", neighborBuilder.ParticlesBuffer);
        _computeShader.SetBuffer(_kernelIndex, "_NeighborStart", neighborBuilder.NeighborStartBuffer);
        _computeShader.SetBuffer(_kernelIndex, "_NeighborCount", neighborBuilder.NeighborCountBuffer);
        _computeShader.SetBuffer(_kernelIndex, "_CandidateNeighbors", neighborBuilder.CandidateNeighborsBuffer);
        _computeShader.SetBuffer(_kernelIndex, "_CollisionFlags", neighborBuilder.CollisionFlagsBuffer);

        _computeShader.GetKernelThreadGroupSizes(_kernelIndex, out uint threadGroupSizeX, out _, out _);
        int safeGroupSize = Math.Max(1, (int)threadGroupSizeX);
        int threadGroupsX = Mathf.CeilToInt(particleCount / (float)safeGroupSize);

        _computeShader.Dispatch(_kernelIndex, threadGroupsX, 1, 1);

        dispatchSw.Stop();
        stats.ComputeShaderMs = dispatchSw.Elapsed.TotalMilliseconds;

        // 2. Transferência dos resultados GPU -> CPU
        Stopwatch downloadSw = Stopwatch.StartNew();

        if (_readbackFlags.Length < candidateCount)
        {
            _readbackFlags = new int[Mathf.NextPowerOfTwo(Mathf.Max(256, candidateCount))];
        }

        neighborBuilder.CollisionFlagsBuffer.GetData(_readbackFlags, 0, 0, candidateCount);

        downloadSw.Stop();
        stats.DownloadFromGpuMs = downloadSw.Elapsed.TotalMilliseconds;

        // 3. Pós-processamento e resolução física na CPU
        Stopwatch resolveSw = Stopwatch.StartNew();

        int[] startArray = GetNeighborStartHost(neighborBuilder, particleCount);
        int[] countArray = GetNeighborCountHost(neighborBuilder, particleCount);
        int[] candidateArray = GetCandidateNeighborsHost(neighborBuilder, candidateCount);

        int collisions = 0;

        for (int i = 0; i < particleCount; i++)
        {
            int start = startArray[i];
            int count = countArray[i];
            if (count <= 0)
                continue;

            Particle pA = particles[i];
            bool modifiedA = false;

            for (int offset = 0; offset < count; offset++)
            {
                int slot = start + offset;
                if (_readbackFlags[slot] == 0)
                    continue;

                int j = candidateArray[slot];
                if (j <= i || j >= particleCount)
                    continue;

                Particle pB = particles[j];
                Vector2 delta = pB.position - pA.position;
                float minDist = pA.radius + pB.radius;
                float distSq = delta.sqrMagnitude;

                if (distSq <= minDist * minDist)
                {
                    collisions++;
                    modifiedA = true;

                    if (collidingFlags != null && collidingFlags.Length == particleCount)
                    {
                        collidingFlags[i] = true;
                        collidingFlags[j] = true;
                    }

                    ResolvePair(ref pA, ref pB, delta, distSq, minDist);
                    particles[j] = pB;
                }
            }

            if (modifiedA)
            {
                particles[i] = pA;
            }
        }

        for (int i = 0; i < particleCount; i++)
        {
            Particle p = particles[i];
            p.position = arena.ClampPosition(p.position, p.radius);
            particles[i] = p;
        }

        resolveSw.Stop();
        stats.PostProcessResolutionMs = resolveSw.Elapsed.TotalMilliseconds;
        stats.CollisionCount = collisions;

        return stats;
    }

    // Acesso rápido aos arrays internos da representação contígua
    private static int[] GetNeighborStartHost(GpuNeighborBufferBuilder builder, int minLen) => builder.NeighborStartHost;
    private static int[] GetNeighborCountHost(GpuNeighborBufferBuilder builder, int minLen) => builder.NeighborCountHost;
    private static int[] GetCandidateNeighborsHost(GpuNeighborBufferBuilder builder, int minLen) => builder.CandidateNeighborsHost;

    private void ResolvePair(ref Particle a, ref Particle b, Vector2 delta, float distSq, float minDist)
    {
        float dist;
        Vector2 normal;

        if (distSq > 1e-8f)
        {
            dist = Mathf.Sqrt(distSq);
            normal = delta / dist;
        }
        else
        {
            dist = 0f;
            normal = Vector2.right;
        }

        float invMassA = a.mass > 1e-6f ? 1f / a.mass : 0f;
        float invMassB = b.mass > 1e-6f ? 1f / b.mass : 0f;
        float invMassSum = invMassA + invMassB;

        if (invMassSum <= 1e-8f)
            return;

        float overlap = Mathf.Max(0f, minDist - dist);
        if (overlap > 0f)
        {
            Vector2 correction = normal * (overlap / invMassSum);
            a.position -= correction * invMassA;
            b.position += correction * invMassB;
        }

        Vector2 relativeVelocity = b.velocity - a.velocity;
        float velocityAlongNormal = Vector2.Dot(relativeVelocity, normal);

        if (velocityAlongNormal > 0f)
            return;

        float impulseMagnitude = -(1f + _restitution) * velocityAlongNormal / invMassSum;
        Vector2 impulse = normal * impulseMagnitude;

        a.velocity -= impulse * invMassA;
        b.velocity += impulse * invMassB;
    }
}