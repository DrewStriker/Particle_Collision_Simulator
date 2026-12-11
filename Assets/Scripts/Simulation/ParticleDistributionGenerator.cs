using System;
using System.Collections.Generic;
using UnityEngine;

public class ParticleDistributionGenerator
{
    private readonly System.Random random;

    public ParticleDistributionGenerator(int seed)
    {
        random = new System.Random(seed);
    }

    public Vector2[] GeneratePositions(
        int count,
        float radius,
        SimulationArena arena,
        DistributionType distribution,
        int clusterCount = 4,
        float clusterSpread = 1.5f,
        Vector2? concentratedCenter = null,
        float concentratedRadius = 2.0f,
        float sparseMinSeparationMultiplier = 3.0f,
        int maxPlacementAttempts = 25)
    {
        if (count < 0)
            throw new ArgumentOutOfRangeException(nameof(count), "Quantidade de partículas não pode ser negativa.");

        Vector2[] positions = new Vector2[count];
        List<Vector2> placed = new List<Vector2>(count);

        // Para distribuições mais densas/agrupadas, exigimos ao menos 2r (sem sobreposição).
        // Para esparsa, exigimos uma separação maior quando possível.
        float minSeparation = distribution == DistributionType.Uniform
            ? radius * 2f * Mathf.Max(1f, sparseMinSeparationMultiplier)
            : radius * 2f;

        Vector2[] clusterCenters = BuildClusterCenters(arena, radius, Mathf.Max(1, clusterCount));
        Vector2 focusCenter = concentratedCenter ?? arena.Center;

        for (int i = 0; i < count; i++)
        {
            Vector2 candidate = Vector2.zero;
            bool accepted = false;

            float currentMinSep = minSeparation;

            for (int attempt = 0; attempt < maxPlacementAttempts; attempt++)
            {
                candidate = SampleCandidate(
                    arena,
                    radius,
                    distribution,
                    clusterCenters,
                    clusterSpread,
                    focusCenter,
                    concentratedRadius
                );

                candidate = arena.ClampPosition(candidate, radius);

                // Após metade das tentativas, relaxa a distância mínima para evitar falhas em cenários muito cheios
                if (attempt == maxPlacementAttempts / 2)
                    currentMinSep = radius * 2f;

                if (!IsOverlapping(candidate, placed, currentMinSep))
                {
                    accepted = true;
                    break;
                }
            }

            // Fallback final: se não couber sem sobrepor no limite de tentativas, usa o último candidato clampeado
            if (!accepted)
                candidate = arena.ClampPosition(candidate, radius);

            positions[i] = candidate;
            placed.Add(candidate);
        }

        return positions;
    }

    public Vector2[] GenerateVelocities(int count, float minSpeed, float maxSpeed)
    {
        Vector2[] velocities = new Vector2[count];
        float minS = Mathf.Max(0f, minSpeed);
        float maxS = Mathf.Max(minS, maxSpeed);

        for (int i = 0; i < count; i++)
        {
            double angle = NextDoubleRange(0.0, Math.PI * 2.0);
            float speed = (float)NextDoubleRange(minS, maxS);
            velocities[i] = new Vector2(
                Mathf.Cos((float)angle) * speed,
                Mathf.Sin((float)angle) * speed
            );
        }

        return velocities;
    }

    private Vector2 SampleCandidate(
        SimulationArena arena,
        float radius,
        DistributionType distribution,
        Vector2[] clusterCenters,
        float clusterSpread,
        Vector2 focusCenter,
        float concentratedRadius)
    {
        switch (distribution)
        {
            case DistributionType.Uniform:
                return new Vector2(
                    (float)NextDoubleRange(arena.minBounds.x + radius, arena.maxBounds.x - radius),
                    (float)NextDoubleRange(arena.minBounds.y + radius, arena.maxBounds.y - radius)
                );

            default:
                throw new ArgumentOutOfRangeException(nameof(distribution));
        }
    }

    private Vector2[] BuildClusterCenters(SimulationArena arena, float radius, int clusterCount)
    {
        Vector2[] centers = new Vector2[clusterCount];
        for (int c = 0; c < clusterCount; c++)
        {
            Vector2 raw = new Vector2(
                (float)NextDoubleRange(arena.minBounds.x + radius, arena.maxBounds.x - radius),
                (float)NextDoubleRange(arena.minBounds.y + radius, arena.maxBounds.y - radius)
            );
            centers[c] = arena.ClampPosition(raw, radius);
        }
        return centers;
    }

    private static bool IsOverlapping(Vector2 candidate, List<Vector2> existing, float minDistance)
    {
        float minDistSqr = minDistance * minDistance;
        for (int i = 0; i < existing.Count; i++)
        {
            Vector2 delta = candidate - existing[i];
            if (delta.sqrMagnitude < minDistSqr)
                return true;
        }
        return false;
    }

    private double NextDoubleRange(double min, double max)
    {
        if (max <= min) return min;
        return min + (random.NextDouble() * (max - min));
    }

    private double NextGaussian(double mean, double stdDev)
    {
        double u1 = Math.Max(1e-7, random.NextDouble());
        double u2 = random.NextDouble();
        double z0 = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        return mean + z0 * stdDev;
    }
}