using UnityEngine;

public struct Particle
{
    public int id;
    public Vector2 position;
    public Vector2 velocity;
    public float radius;
    public float mass;
}

public enum DistributionType
{
    Uniform    
}