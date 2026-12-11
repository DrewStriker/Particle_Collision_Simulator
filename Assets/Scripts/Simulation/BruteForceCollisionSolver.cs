using System.Diagnostics;
using UnityEngine;

public struct CollisionStats
{
    public long CandidatePairs;
    public int CollisionCount;
    public double DetectionAndResolutionMs;
}

public class BruteForceCollisionSolver
{
    private readonly float _restitution;

    public BruteForceCollisionSolver(float restitution = 1.0f)
    {
        _restitution = Mathf.Clamp01(restitution);
    }

    /// <summary>
    /// Executa detecção par a par (sem duplicatas) e resolução física na CPU.
    /// </summary>
    public CollisionStats Solve(Particle[] particles, SimulationArena arena, bool[] collidingFlags = null)
    {
        Stopwatch sw = Stopwatch.StartNew();

        CollisionStats stats = new CollisionStats
        {
            CandidatePairs = 0,
            CollisionCount = 0,
            DetectionAndResolutionMs = 0.0
        };

        if (particles == null || particles.Length < 2)
        {
            sw.Stop();
            stats.DetectionAndResolutionMs = sw.Elapsed.TotalMilliseconds;
            return stats;
        }

        int count = particles.Length;
        stats.CandidatePairs = (long)count * (count - 1) / 2;

        if (collidingFlags != null && collidingFlags.Length == count)
        {
            System.Array.Clear(collidingFlags, 0, count);
        }

        for (int i = 0; i < count; i++)
        {
            Particle pA = particles[i];

            for (int j = i + 1; j < count; j++)
            {
                Particle pB = particles[j];

                Vector2 delta = pB.position - pA.position;
                float minDist = pA.radius + pB.radius;
                float minDistSq = minDist * minDist;
                float distSq = delta.sqrMagnitude;

                if (distSq <= minDistSq)
                {
                    stats.CollisionCount++;

                    if (collidingFlags != null && collidingFlags.Length == count)
                    {
                        collidingFlags[i] = true;
                        collidingFlags[j] = true;
                    }

                    ResolvePair(ref pA, ref pB, delta, distSq, minDist);
                    particles[j] = pB;
                }
            }

            particles[i] = pA;
        }

        // Garante que nenhuma separação de colisão empurrou partícula para fora da arena
        for (int i = 0; i < count; i++)
        {
            Particle p = particles[i];
            p.position = arena.ClampPosition(p.position, p.radius);
            particles[i] = p;
        }

        sw.Stop();
        stats.DetectionAndResolutionMs = sw.Elapsed.TotalMilliseconds;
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
            // Caso raro de centros coincidentes: usa normal arbitrária unitária
            dist = 0f;
            normal = Vector2.right;
        }

        float invMassA = a.mass > 1e-6f ? 1f / a.mass : 0f;
        float invMassB = b.mass > 1e-6f ? 1f / b.mass : 0f;
        float invMassSum = invMassA + invMassB;

        if (invMassSum <= 1e-8f)
            return;

        // 1. Correção posicional para remover sobreposição
        float overlap = Mathf.Max(0f, minDist - dist);
        if (overlap > 0f)
        {
            Vector2 correction = normal * (overlap / invMassSum);
            a.position -= correction * invMassA;
            b.position += correction * invMassB;
        }

        // 2. Impulso elástico ao longo da normal
        Vector2 relativeVelocity = b.velocity - a.velocity;
        float velocityAlongNormal = Vector2.Dot(relativeVelocity, normal);

        // Se já estão se afastando, não aplica impulso de repulsão
        if (velocityAlongNormal > 0f)
            return;

        float impulseMagnitude = -(1f + _restitution) * velocityAlongNormal / invMassSum;
        Vector2 impulse = normal * impulseMagnitude;

        a.velocity -= impulse * invMassA;
        b.velocity += impulse * invMassB;
    }
}