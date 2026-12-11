using System;
using UnityEngine;

public class SimulationManager : MonoBehaviour
{
    public enum CollisionStrategyMode
    {
        BruteForceCPU,
        UniformGridCPU,
        UniformGridGPU
    }

    [Header("Configuração da Simulação")]
    [SerializeField] private int particleCount = 200;
    [SerializeField] private float particleRadius = 0.25f;
    [SerializeField] private float particleMass = 1.0f;
    [SerializeField] private float minSpeed = 1.0f;
    [SerializeField] private float maxSpeed = 4.0f;
    [SerializeField] private int seed = 42;
    [SerializeField] private bool runOnStart = true;

    [Header("Arena 2D")]
    [SerializeField] private Vector2 arenaMinBounds = new Vector2(-10f, -6f);
    [SerializeField] private Vector2 arenaMaxBounds = new Vector2(10f, 6f);

    [Header("Distribuição Espacial Inicial")]
    [SerializeField] private DistributionType distributionType = DistributionType.Uniform;
    [SerializeField] private int clusterCount = 4;
    [SerializeField] private float clusterSpread = 1.5f;
    [SerializeField] private bool useCustomConcentratedCenter = false;
    [SerializeField] private Vector2 concentratedCenter = Vector2.zero;
    [SerializeField] private float concentratedRadius = 2.0f;
    [SerializeField] private float sparseMinSeparationMultiplier = 3.0f;

    [Header("Estratégia de Colisão e Física")]
    [SerializeField] private CollisionStrategyMode collisionMode = CollisionStrategyMode.UniformGridCPU;
    [SerializeField][Range(0f, 1f)] private float restitution = 1.0f;
    [Tooltip("Multiplicador em relação ao raio r (2.0 = diâmetro 2r, 3.0 = 3r, 4.0 = 4r).")]
    [SerializeField] private float cellRadiusMultiplier = 2.0f;

    [Header("GPU / Compute Shader")]
    [SerializeField] private ComputeShader collisionComputeShader;

    [Header("Debug / Gizmos")]
    [SerializeField] private bool drawArenaGizmos = true;
    [SerializeField] private bool drawInnerBoundsGizmos = true;
    [SerializeField] private bool drawGridGizmos = true;
    [SerializeField] private bool drawParticleGizmos = true;
    [SerializeField] private bool drawVelocityVectors = true;
    [SerializeField] private bool highlightCollidingGizmos = true;
    [SerializeField][Range(1, 500)] private int maxGizmoParticles = 100;
    [SerializeField][Range(12, 64)] private int circleSegments = 24;

    public void SetParticleCount(int newCount)
    {
        particleCount = Mathf.Max(0, newCount);
        InitializeSimulation();
    }

    private BruteForceCollisionSolver _bruteForceSolver;
    private UniformGridCollisionSolver _uniformGridSolver;
    private GpuNeighborBufferBuilder _gpuNeighborBuilder;
    private GpuCollisionDispatcher _gpuDispatcher;
    private bool[] _collidingFlags;

    public bool IsParticleColliding(int index)
    {
        return _collidingFlags != null && index >= 0 && index < _collidingFlags.Length && _collidingFlags[index];
    }
    public float CellRadiusMultiplier => cellRadiusMultiplier;
    public SimulationArena Arena { get; private set; }
    public Particle[] Particles { get; private set; } = Array.Empty<Particle>();
    public int ParticleCount => Particles?.Length ?? 0;
    public float ParticleRadius => Mathf.Max(0.001f, particleRadius);
    public bool IsSimulating { get; set; }

    public CollisionStrategyMode ActiveCollisionMode => collisionMode;
    public CollisionStats LastBruteForceStats { get; private set; }
    public UniformGridStats LastUniformGridStats { get; private set; }
    public NeighborTransferStats LastNeighborTransferStats { get; private set; }
    public GpuExecutionStats LastGpuStats { get; private set; }
    public GpuNeighborBufferBuilder GpuNeighborBuilder => _gpuNeighborBuilder;

    public long LastCandidatePairs
    {
        get
        {
            return collisionMode switch
            {
                CollisionStrategyMode.UniformGridCPU => LastUniformGridStats.CandidatePairs,
                CollisionStrategyMode.UniformGridGPU => LastNeighborTransferStats.TotalCandidateEntries,
                _ => LastBruteForceStats.CandidatePairs
            };
        }
    }

    public int LastCollisionCount
    {
        get
        {
            return collisionMode switch
            {
                CollisionStrategyMode.UniformGridCPU => LastUniformGridStats.CollisionCount,
                CollisionStrategyMode.UniformGridGPU => LastGpuStats.CollisionCount,
                _ => LastBruteForceStats.CollisionCount
            };
        }
    }

    public double LastCollisionStepMs
    {
        get
        {
            return collisionMode switch
            {
                CollisionStrategyMode.UniformGridCPU => LastUniformGridStats.TotalMs,
                CollisionStrategyMode.UniformGridGPU =>
                    LastUniformGridStats.GridBuildMs +
                    LastNeighborTransferStats.BuildRepresentationMs +
                    LastNeighborTransferStats.UploadToGpuMs +
                    LastGpuStats.TotalGpuPipelineMs,
                _ => LastBruteForceStats.DetectionAndResolutionMs
            };
        }
    }

    private void Awake()
    {
        RebuildArena();
        InitializeSimulation();
        IsSimulating = runOnStart;
    }

    private void FixedUpdate()
    {
        if (!IsSimulating || Particles == null || Particles.Length == 0)
            return;

        StepMovementAndBounds(Time.fixedDeltaTime);
        StepCollisions();
    }

    private void OnDestroy()
    {
        _gpuNeighborBuilder?.Dispose();
        _gpuNeighborBuilder = null;
    }

    [ContextMenu("Reinicializar Simulação")]
    public void InitializeSimulation()
    {
        RebuildArena();

        int count = Mathf.Max(0, particleCount);
        float radius = ParticleRadius;
        float mass = Mathf.Max(0.0001f, particleMass);

        ParticleDistributionGenerator generator = new ParticleDistributionGenerator(seed);
        Vector2? focus = useCustomConcentratedCenter ? concentratedCenter : (Vector2?)null;

        Vector2[] positions = generator.GeneratePositions(
            count: count,
            radius: radius,
            arena: Arena,
            distribution: distributionType,
            clusterCount: clusterCount,
            clusterSpread: clusterSpread,
            concentratedCenter: focus,
            concentratedRadius: concentratedRadius,
            sparseMinSeparationMultiplier: sparseMinSeparationMultiplier
        );

        Vector2[] velocities = generator.GenerateVelocities(count, minSpeed, maxSpeed);

        Particles = new Particle[count];
        for (int i = 0; i < count; i++)
        {
            Particles[i] = new Particle
            {
                id = i,
                position = positions[i],
                velocity = velocities[i],
                radius = radius,
                mass = mass
            };
        }

        _bruteForceSolver = new BruteForceCollisionSolver(restitution);
        _uniformGridSolver = new UniformGridCollisionSolver(restitution);

        if (_gpuNeighborBuilder == null)
            _gpuNeighborBuilder = new GpuNeighborBufferBuilder();

        _gpuDispatcher = new GpuCollisionDispatcher(collisionComputeShader, restitution);
        _collidingFlags = new bool[Particles.Length];

        LastBruteForceStats = default;
        LastUniformGridStats = default;
        LastNeighborTransferStats = default;
        LastGpuStats = default;
    }

    public void SetCollisionMode(CollisionStrategyMode newMode)
    {
        collisionMode = newMode;
    }

    public void SetCellRadiusMultiplier(float multiplier)
    {
        cellRadiusMultiplier = Mathf.Max(1f, multiplier);
    }

    public void StepMovementAndBounds(float deltaTime)
    {
        if (deltaTime <= 0f || Particles == null)
            return;

        float minX = Arena.minBounds.x;
        float maxX = Arena.maxBounds.x;
        float minY = Arena.minBounds.y;
        float maxY = Arena.maxBounds.y;

        for (int i = 0; i < Particles.Length; i++)
        {
            Particle p = Particles[i];
            float r = p.radius;

            p.position += p.velocity * deltaTime;

            float leftLimit = minX + r;
            float rightLimit = maxX - r;
            if (p.position.x < leftLimit)
            {
                p.position.x = leftLimit;
                if (p.velocity.x < 0f)
                    p.velocity.x = -p.velocity.x;
            }
            else if (p.position.x > rightLimit)
            {
                p.position.x = rightLimit;
                if (p.velocity.x > 0f)
                    p.velocity.x = -p.velocity.x;
            }

            float bottomLimit = minY + r;
            float topLimit = maxY - r;
            if (p.position.y < bottomLimit)
            {
                p.position.y = bottomLimit;
                if (p.velocity.y < 0f)
                    p.velocity.y = -p.velocity.y;
            }
            else if (p.position.y > topLimit)
            {
                p.position.y = topLimit;
                if (p.velocity.y > 0f)
                    p.velocity.y = -p.velocity.y;
            }

            Particles[i] = p;
        }
    }

    public void StepCollisions()
    {
        if (Particles == null || Particles.Length < 2)
            return;

        if (_collidingFlags == null || _collidingFlags.Length != Particles.Length)
            _collidingFlags = new bool[Particles.Length];

        float cellSize = Mathf.Max(0.001f, ParticleRadius * Mathf.Max(1f, cellRadiusMultiplier));

        switch (collisionMode)
        {
            case CollisionStrategyMode.BruteForceCPU:
                if (_bruteForceSolver == null)
                    _bruteForceSolver = new BruteForceCollisionSolver(restitution);

                LastBruteForceStats = _bruteForceSolver.Solve(Particles, Arena, _collidingFlags);
                break;

            case CollisionStrategyMode.UniformGridCPU:
                if (_uniformGridSolver == null)
                    _uniformGridSolver = new UniformGridCollisionSolver(restitution);

                LastUniformGridStats = _uniformGridSolver.Solve(
                    particles: Particles,
                    arena: Arena,
                    cellSize: cellSize,
                    collidingFlags: _collidingFlags,
                    rebuildGrid: true
                );
                break;

            case CollisionStrategyMode.UniformGridGPU:
                PrepareGridAndGpuBuffers(cellSize);

                if (_gpuDispatcher == null || !_gpuDispatcher.IsReady)
                    _gpuDispatcher = new GpuCollisionDispatcher(collisionComputeShader, restitution);

                if (_gpuDispatcher != null && _gpuDispatcher.IsReady)
                {
                    LastGpuStats = _gpuDispatcher.DetectAndResolve(
                        particles: Particles,
                        arena: Arena,
                        neighborBuilder: _gpuNeighborBuilder,
                        collidingFlags: _collidingFlags
                    );
                }
                break;
        }
    }

    /// <summary>
    /// Executa a construção da Uniform Grid na CPU, gera a representação contígua de vizinhos
    /// e envia os dados para os ComputeBuffers da GPU.
    /// </summary>
    public void PrepareGridAndGpuBuffers(float cellSize)
    {
        if (_uniformGridSolver == null)
            _uniformGridSolver = new UniformGridCollisionSolver(restitution);

        if (_gpuNeighborBuilder == null)
            _gpuNeighborBuilder = new GpuNeighborBufferBuilder();

        int occupiedCells;
        double gridBuildMs = _uniformGridSolver.BuildGrid(Particles, Arena, cellSize, out occupiedCells);

        NeighborTransferStats transferStats = _gpuNeighborBuilder.BuildAndUpload(
            particles: Particles,
            arena: Arena,
            cellSize: cellSize,
            cells: _uniformGridSolver.Cells,
            cols: _uniformGridSolver.Columns,
            rows: _uniformGridSolver.Rows
        );

        LastUniformGridStats = new UniformGridStats
        {
            Columns = _uniformGridSolver.Columns,
            Rows = _uniformGridSolver.Rows,
            CellSize = cellSize,
            OccupiedCellsCount = occupiedCells,
            CandidatePairs = transferStats.TotalCandidateEntries,
            CollisionCount = 0,
            GridBuildMs = gridBuildMs,
            DetectionAndResolutionMs = 0.0
        };

        LastNeighborTransferStats = transferStats;
    }

    private void RebuildArena()
    {
        float x0 = Mathf.Min(arenaMinBounds.x, arenaMaxBounds.x);
        float x1 = Mathf.Max(arenaMinBounds.x, arenaMaxBounds.x);
        float y0 = Mathf.Min(arenaMinBounds.y, arenaMaxBounds.y);
        float y1 = Mathf.Max(arenaMinBounds.y, arenaMaxBounds.y);

        if (Mathf.Approximately(x0, x1)) x1 = x0 + 1f;
        if (Mathf.Approximately(y0, y1)) y1 = y0 + 1f;

        arenaMinBounds = new Vector2(x0, y0);
        arenaMaxBounds = new Vector2(x1, y1);
        Arena = new SimulationArena(arenaMinBounds, arenaMaxBounds);
    }

    private void OnDrawGizmos()
    {
        SimulationArena drawArena = Application.isPlaying
            ? Arena
            : new SimulationArena(
                new Vector2(Mathf.Min(arenaMinBounds.x, arenaMaxBounds.x), Mathf.Min(arenaMinBounds.y, arenaMaxBounds.y)),
                new Vector2(Mathf.Max(arenaMinBounds.x, arenaMaxBounds.x), Mathf.Max(arenaMinBounds.y, arenaMaxBounds.y))
            );

        if (drawArenaGizmos)
        {
            Gizmos.color = Color.cyan;
            Gizmos.DrawWireCube(
                new Vector3(drawArena.Center.x, drawArena.Center.y, 0f),
                new Vector3(drawArena.Width, drawArena.Height, 0.01f)
            );
        }

        float effectiveRadius = Application.isPlaying ? ParticleRadius : Mathf.Max(0.001f, particleRadius);

        if (drawInnerBoundsGizmos)
        {
            float innerWidth = Mathf.Max(0f, drawArena.Width - effectiveRadius * 2f);
            float innerHeight = Mathf.Max(0f, drawArena.Height - effectiveRadius * 2f);
            Gizmos.color = new Color(0.2f, 0.8f, 1f, 0.35f);
            Gizmos.DrawWireCube(
                new Vector3(drawArena.Center.x, drawArena.Center.y, 0f),
                new Vector3(innerWidth, innerHeight, 0.01f)
            );
        }

        if (drawGridGizmos && Application.isPlaying &&
            collisionMode != CollisionStrategyMode.BruteForceCPU &&
            _uniformGridSolver != null &&
            _uniformGridSolver.Columns > 0 &&
            _uniformGridSolver.Rows > 0)
        {
            int cols = _uniformGridSolver.Columns;
            int rows = _uniformGridSolver.Rows;

            if (cols * rows <= 4000)
            {
                for (int cy = 0; cy < rows; cy++)
                {
                    for (int cx = 0; cx < cols; cx++)
                    {
                        int idx = cy * cols + cx;
                        bool occupied = _uniformGridSolver.GetCellParticleCount(idx) > 0;
                        Bounds cellBounds = _uniformGridSolver.GetCellBounds(cx, cy);

                        Gizmos.color = occupied
                            ? new Color(0.2f, 1f, 0.4f, 0.35f)
                            : new Color(1f, 1f, 1f, 0.08f);

                        Gizmos.DrawWireCube(cellBounds.center, cellBounds.size);
                    }
                }
            }
        }

        if (drawParticleGizmos && Application.isPlaying && Particles != null)
        {
            int limit = Mathf.Min(Particles.Length, Mathf.Max(0, maxGizmoParticles));

            for (int i = 0; i < limit; i++)
            {
                Particle p = Particles[i];
                Vector3 pos = new Vector3(p.position.x, p.position.y, 0f);

                bool isColliding = highlightCollidingGizmos &&
                                   _collidingFlags != null &&
                                   i < _collidingFlags.Length &&
                                   _collidingFlags[i];

                Gizmos.color = isColliding ? Color.red : Color.yellow;
                DrawCircle2D(pos, p.radius, circleSegments);

                if (drawVelocityVectors)
                {
                    Gizmos.color = Color.green;
                    float arrowLength = Mathf.Min(p.radius * 2.5f, p.velocity.magnitude * Time.fixedDeltaTime * 8f);
                    if (p.velocity.sqrMagnitude > 0.0001f && arrowLength > 0.001f)
                    {
                        Vector3 dir = new Vector3(p.velocity.x, p.velocity.y, 0f).normalized;
                        Gizmos.DrawLine(pos, pos + dir * arrowLength);
                    }
                }
            }
        }
    }

    private static void DrawCircle2D(Vector3 center, float radius, int segments)
    {
        if (radius <= 0f || segments < 3)
            return;

        float angleStep = Mathf.PI * 2f / segments;
        Vector3 prevPoint = center + new Vector3(Mathf.Cos(0f) * radius, Mathf.Sin(0f) * radius, 0f);

        for (int s = 1; s <= segments; s++)
        {
            float angle = s * angleStep;
            Vector3 nextPoint = center + new Vector3(Mathf.Cos(angle) * radius, Mathf.Sin(angle) * radius, 0f);
            Gizmos.DrawLine(prevPoint, nextPoint);
            prevPoint = nextPoint;
        }
    }
}