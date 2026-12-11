using System;
using System.Collections.Generic;
using System.Diagnostics;
using UnityEngine;

public struct UniformGridStats
{
    public int Columns;
    public int Rows;
    public float CellSize;
    public int OccupiedCellsCount;
    public long CandidatePairs;
    public int CollisionCount;
    public double GridBuildMs;
    public double DetectionAndResolutionMs;
    public double TotalMs => GridBuildMs + DetectionAndResolutionMs;
}

public class UniformGridCollisionSolver
{
    private readonly float _restitution;
    private List<int>[] _cells;
    private int _cols;
    private int _rows;
    private float _cellSize;
    private SimulationArena _arena;

    public int Columns => _cols;
    public int Rows => _rows;
    public float CellSize => _cellSize;
    public List<int>[] Cells => _cells;
    public SimulationArena Arena => _arena;

    public UniformGridCollisionSolver(float restitution = 1.0f)
    {
        _restitution = Mathf.Clamp01(restitution);
    }

    public static float ComputeCellSize(float particleRadius, float diameterMultiplier = 2.0f)
    {
        float r = Mathf.Max(0.0001f, particleRadius);
        float mult = Mathf.Max(0.5f, diameterMultiplier);
        return (2f * r) * (mult / 2f); // Ex.: mult = 2 => 2r; mult = 3 => 3r; mult = 4 => 4r
    }

    public void EnsureCapacity(SimulationArena arena, float cellSize)
    {
        float safeCellSize = Mathf.Max(0.001f, cellSize);
        int newCols = Mathf.Max(1, Mathf.CeilToInt(arena.Width / safeCellSize));
        int newRows = Mathf.Max(1, Mathf.CeilToInt(arena.Height / safeCellSize));
        int totalCells = newCols * newRows;

        bool geometryChanged =
            _cells == null ||
            newCols != _cols ||
            newRows != _rows ||
            !Mathf.Approximately(safeCellSize, _cellSize) ||
            _arena.minBounds != arena.minBounds ||
            _arena.maxBounds != arena.maxBounds;

        if (!geometryChanged)
            return;

        _arena = arena;
        _cellSize = safeCellSize;
        _cols = newCols;
        _rows = newRows;

        _cells = new List<int>[totalCells];
        for (int c = 0; c < totalCells; c++)
        {
            _cells[c] = new List<int>(8);
        }
    }

    public int GetCellIndex(Vector2 position)
    {
        int cx = Mathf.FloorToInt((position.x - _arena.minBounds.x) / _cellSize);
        int cy = Mathf.FloorToInt((position.y - _arena.minBounds.y) / _cellSize);

        cx = Mathf.Clamp(cx, 0, _cols - 1);
        cy = Mathf.Clamp(cy, 0, _rows - 1);

        return cy * _cols + cx;
    }

    public void GetCellCoords(int cellIndex, out int cx, out int cy)
    {
        cx = cellIndex % _cols;
        cy = cellIndex / _cols;
    }

    public Bounds GetCellBounds(int cx, int cy)
    {
        float x0 = _arena.minBounds.x + cx * _cellSize;
        float y0 = _arena.minBounds.y + cy * _cellSize;
        Vector2 center = new Vector2(x0 + _cellSize * 0.5f, y0 + _cellSize * 0.5f);
        return new Bounds(new Vector3(center.x, center.y, 0f), new Vector3(_cellSize, _cellSize, 0.01f));
    }

    public int GetCellParticleCount(int cellIndex)
    {
        if (_cells == null || cellIndex < 0 || cellIndex >= _cells.Length)
            return 0;
        return _cells[cellIndex].Count;
    }

    /// <summary>
    /// Reconstrói a grelha com base nas posições atuais das partículas.
    /// </summary>
    public double BuildGrid(Particle[] particles, SimulationArena arena, float cellSize, out int occupiedCells)
    {
        Stopwatch sw = Stopwatch.StartNew();

        EnsureCapacity(arena, cellSize);

        int totalCells = _cells.Length;
        for (int c = 0; c < totalCells; c++)
        {
            _cells[c].Clear();
        }

        int count = particles?.Length ?? 0;
        for (int i = 0; i < count; i++)
        {
            int cellIdx = GetCellIndex(particles[i].position);
            _cells[cellIdx].Add(i);
        }

        occupiedCells = 0;
        for (int c = 0; c < totalCells; c++)
        {
            if (_cells[c].Count > 0)
                occupiedCells++;
        }

        sw.Stop();
        return sw.Elapsed.TotalMilliseconds;
    }

    /// <summary>
    /// Consulta a célula da partícula e as células vizinhas para detetar e resolver colisões.
    /// </summary>
    public UniformGridStats Solve(
        Particle[] particles,
        SimulationArena arena,
        float cellSize,
        bool[] collidingFlags = null,
        bool rebuildGrid = true)
    {
        UniformGridStats stats = new UniformGridStats
        {
            CellSize = Mathf.Max(0.001f, cellSize)
        };

        if (particles == null || particles.Length < 2)
        {
            EnsureCapacity(arena, cellSize);
            stats.Columns = _cols;
            stats.Rows = _rows;
            return stats;
        }

        int occupiedCells = 0;
        if (rebuildGrid || _cells == null)
        {
            stats.GridBuildMs = BuildGrid(particles, arena, cellSize, out occupiedCells);
        }
        else
        {
            for (int c = 0; c < _cells.Length; c++)
            {
                if (_cells[c].Count > 0)
                    occupiedCells++;
            }
        }

        stats.Columns = _cols;
        stats.Rows = _rows;
        stats.OccupiedCellsCount = occupiedCells;

        Stopwatch sw = Stopwatch.StartNew();

        int count = particles.Length;
        if (collidingFlags != null && collidingFlags.Length == count)
        {
            Array.Clear(collidingFlags, 0, count);
        }

        long candidatePairs = 0;
        int collisions = 0;

        for (int i = 0; i < count; i++)
        {
            Particle pA = particles[i];

            int cx = Mathf.Clamp(Mathf.FloorToInt((pA.position.x - arena.minBounds.x) / _cellSize), 0, _cols - 1);
            int cy = Mathf.Clamp(Mathf.FloorToInt((pA.position.y - arena.minBounds.y) / _cellSize), 0, _rows - 1);

            int minX = Mathf.Max(0, cx - 1);
            int maxX = Mathf.Min(_cols - 1, cx + 1);
            int minY = Mathf.Max(0, cy - 1);
            int maxY = Mathf.Min(_rows - 1, cy + 1);

            for (int ny = minY; ny <= maxY; ny++)
            {
                int rowOffset = ny * _cols;
                for (int nx = minX; nx <= maxX; nx++)
                {
                    List<int> bucket = _cells[rowOffset + nx];
                    for (int k = 0; k < bucket.Count; k++)
                    {
                        int j = bucket[k];

                        // Garante que cada par único (i, j) seja avaliado apenas uma vez
                        if (j <= i)
                            continue;

                        candidatePairs++;

                        Particle pB = particles[j];
                        Vector2 delta = pB.position - pA.position;
                        float minDist = pA.radius + pB.radius;
                        float minDistSq = minDist * minDist;
                        float distSq = delta.sqrMagnitude;

                        if (distSq <= minDistSq)
                        {
                            collisions++;

                            if (collidingFlags != null && collidingFlags.Length == count)
                            {
                                collidingFlags[i] = true;
                                collidingFlags[j] = true;
                            }

                            ResolvePair(ref pA, ref pB, delta, distSq, minDist);
                            particles[j] = pB;
                        }
                    }
                }
            }

            particles[i] = pA;
        }

        for (int i = 0; i < count; i++)
        {
            Particle p = particles[i];
            p.position = arena.ClampPosition(p.position, p.radius);
            particles[i] = p;
        }

        sw.Stop();
        stats.DetectionAndResolutionMs = sw.Elapsed.TotalMilliseconds;
        stats.CandidatePairs = candidatePairs;
        stats.CollisionCount = collisions;

        return stats;
    }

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