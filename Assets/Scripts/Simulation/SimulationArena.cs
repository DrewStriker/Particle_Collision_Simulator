using System;
using UnityEngine;



[Serializable]
public struct SimulationArena
{
    public Vector2 minBounds;
    public Vector2 maxBounds;

    public float Width => maxBounds.x - minBounds.x;
    public float Height => maxBounds.y - minBounds.y;
    public Vector2 Center => (minBounds + maxBounds) * 0.5f;

    public SimulationArena(Vector2 minBounds, Vector2 maxBounds)
    {
        if (maxBounds.x <= minBounds.x || maxBounds.y <= minBounds.y)
            throw new ArgumentException("maxBounds deve ser maior que minBounds em ambos os eixos.");

        this.minBounds = minBounds;
        this.maxBounds = maxBounds;
    }

    public static SimulationArena FromSizeCentered(float width, float height, Vector2 center = default)
    {
        Vector2 halfSize = new Vector2(width * 0.5f, height * 0.5f);
        return new SimulationArena(center - halfSize, center + halfSize);
    }

    public Vector2 ClampPosition(Vector2 position, float radius)
    {
        float minX = minBounds.x + radius;
        float maxX = maxBounds.x - radius;
        float minY = minBounds.y + radius;
        float maxY = maxBounds.y - radius;

        if (minX > maxX) minX = maxX = Center.x;
        if (minY > maxY) minY = maxY = Center.y;

        return new Vector2(
            Mathf.Clamp(position.x, minX, maxX),
            Mathf.Clamp(position.y, minY, maxY)
        );
    }
}

