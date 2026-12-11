using System.Collections.Generic;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

[RequireComponent(typeof(SimulationManager))]
public class ParticleVisualizerAndHud : MonoBehaviour
{
    [Header("Visualização")]
    [SerializeField] private Camera targetCamera;
    [SerializeField] private Material particleMaterial;
    [SerializeField] private Material overlayMaterial;
    [SerializeField] private bool showParticles = true;
    [SerializeField] private bool showGrid = true;
    [SerializeField] private bool showOccupiedCells = true;
    [SerializeField] private bool showSelectedParticleNeighbors = true;
    [SerializeField] private bool highlightCollisions = true;
    [SerializeField] private bool showHud = true;
    [SerializeField][Range(8, 48)] private int circleSegments = 20;
    [SerializeField][Min(0.005f)] private float gridLineThickness = 0.03f;

    [Header("Cores")]
    [SerializeField] private Color normalParticleColor = new Color(1.0f, 0.85f, 0.15f, 1.0f);
    [SerializeField] private Color collidingParticleColor = new Color(1.0f, 0.22f, 0.22f, 1.0f);
    [SerializeField] private Color selectedParticleColor = new Color(0.15f, 0.9f, 1.0f, 1.0f);
    [SerializeField] private Color neighborParticleColor = new Color(0.35f, 1.0f, 0.45f, 1.0f);
    [SerializeField] private Color arenaBorderColor = Color.cyan;
    [SerializeField] private Color gridLineColor = new Color(1.0f, 1.0f, 1.0f, 0.25f);
    [SerializeField] private Color occupiedCellColor = new Color(0.2f, 1.0f, 0.45f, 0.22f);
    [SerializeField] private Color selectedCellColor = new Color(0.15f, 0.85f, 1.0f, 0.32f);

    private SimulationManager _sim;
    private Mesh _circleMesh;
    private Mesh _quadMesh;
    private Material _runtimeParticleMat;
    private Material _runtimeOverlayMat;

    private readonly List<int> _selectedNeighbors = new List<int>(128);
    private int _selectedParticleId = -1;
    private float _smoothedFrameTimeMs = 16.67f;
    private string _particleCountInput = "";
    private int _lastSyncedParticleCount = -1;

    private void Awake()
    {
        _sim = GetComponent<SimulationManager>();
        if (targetCamera == null)
            targetCamera = Camera.main;

        CreateMeshesAndMaterials();
    }

    private void OnDestroy()
    {
        if (_circleMesh != null) Destroy(_circleMesh);
        if (_quadMesh != null) Destroy(_quadMesh);
        if (_runtimeParticleMat != null) Destroy(_runtimeParticleMat);
        if (_runtimeOverlayMat != null) Destroy(_runtimeOverlayMat);
    }

    private void Update()
    {
        float instantMs = Time.unscaledDeltaTime * 1000f;
        if (instantMs > 0f)
            _smoothedFrameTimeMs = Mathf.Lerp(_smoothedFrameTimeMs, instantMs, 0.15f);

        HandleSelectionInput();
    }

    private void LateUpdate()
    {
        if (_sim == null || _sim.Particles == null || _sim.Particles.Length == 0)
            return;

        UpdateSelectedNeighborsCache();

        Camera cam = targetCamera != null ? targetCamera : Camera.main;
        Material pMat = particleMaterial != null ? particleMaterial : _runtimeParticleMat;
        Material oMat = overlayMaterial != null ? overlayMaterial : _runtimeOverlayMat;

        if (_quadMesh != null && oMat != null)
        {
            DrawArenaBorderMesh(oMat, cam);
            if (showGrid || showOccupiedCells || showSelectedParticleNeighbors)
                DrawGridAndSelectionMesh(oMat, cam);
        }

        if (showParticles && _circleMesh != null && pMat != null)
        {
            RenderParticles(pMat, cam);
        }
    }

    private void HandleSelectionInput()
    {
        if (_sim == null || _sim.Particles == null || _sim.Particles.Length == 0)
            return;

        bool clicked = false;
        Vector2 screenPos = Vector2.zero;

#if ENABLE_INPUT_SYSTEM
        if (Mouse.current != null && Mouse.current.leftButton.wasPressedThisFrame)
        {
            clicked = true;
            screenPos = Mouse.current.position.ReadValue();
        }
#else
        if (Input.GetMouseButtonDown(0))
        {
            clicked = true;
            screenPos = Input.mousePosition;
        }
#endif

        if (!clicked)
            return;

        if (showHud)
        {
            Rect hudRect = new Rect(12f, 12f, 340f, 415f);
            Vector2 guiMouse = new Vector2(screenPos.x, Screen.height - screenPos.y);
            if (hudRect.Contains(guiMouse))
                return;
        }

        Camera cam = targetCamera != null ? targetCamera : Camera.main;
        if (cam == null)
            return;

        float zDist = Mathf.Abs(cam.transform.position.z);
        Vector3 mouseWorld = cam.ScreenToWorldPoint(new Vector3(screenPos.x, screenPos.y, zDist));
        Vector2 clickPos = new Vector2(mouseWorld.x, mouseWorld.y);

        float bestDistSq = float.MaxValue;
        int bestId = -1;
        float pickTolerance = Mathf.Max(_sim.ParticleRadius * 2.5f, 0.5f);
        float maxPickDistSq = pickTolerance * pickTolerance;

        Particle[] particles = _sim.Particles;
        for (int i = 0; i < particles.Length; i++)
        {
            float dSq = (particles[i].position - clickPos).sqrMagnitude;
            if (dSq < bestDistSq && dSq <= maxPickDistSq)
            {
                bestDistSq = dSq;
                bestId = particles[i].id;
            }
        }

        _selectedParticleId = bestId;
    }

    private void UpdateSelectedNeighborsCache()
    {
        _selectedNeighbors.Clear();

        if (!showSelectedParticleNeighbors || _selectedParticleId < 0 || _selectedParticleId >= _sim.ParticleCount)
            return;

        Particle selected = _sim.Particles[_selectedParticleId];
        float searchRadius = Mathf.Max(_sim.ParticleRadius * 4f, _sim.ParticleRadius * _sim.CellRadiusMultiplier * 1.5f);
        float searchRadiusSq = searchRadius * searchRadius;

        var builder = _sim.GpuNeighborBuilder;
        if (_sim.ActiveCollisionMode == SimulationManager.CollisionStrategyMode.UniformGridGPU &&
            builder != null &&
            builder.NeighborStartHost != null &&
            builder.NeighborCountHost != null &&
            builder.CandidateNeighborsHost != null &&
            _selectedParticleId < builder.NeighborStartHost.Length)
        {
            int start = builder.NeighborStartHost[_selectedParticleId];
            int count = builder.NeighborCountHost[_selectedParticleId];
            for (int k = 0; k < count; k++)
            {
                int slot = start + k;
                if (slot >= 0 && slot < builder.CandidateNeighborsHost.Length)
                {
                    int j = builder.CandidateNeighborsHost[slot];
                    if (j >= 0 && j < _sim.ParticleCount)
                        _selectedNeighbors.Add(j);
                }
            }
        }

        for (int i = 0; i < _sim.ParticleCount; i++)
        {
            if (i == _selectedParticleId)
                continue;

            float distSq = (_sim.Particles[i].position - selected.position).sqrMagnitude;
            if (distSq <= searchRadiusSq && !_selectedNeighbors.Contains(i))
            {
                _selectedNeighbors.Add(i);
            }
        }
    }

    private void RenderParticles(Material mat, Camera cam)
    {
        Particle[] particles = _sim.Particles;
        int count = particles.Length;

        for (int i = 0; i < count; i++)
        {
            Particle p = particles[i];
            Color color = normalParticleColor;

            if (i == _selectedParticleId)
                color = selectedParticleColor;
            else if (showSelectedParticleNeighbors && _selectedNeighbors.Contains(i))
                color = neighborParticleColor;
            else if (highlightCollisions && _sim.IsParticleColliding(i))
                color = collidingParticleColor;

            color.a = 1f;

            Matrix4x4 matrix = Matrix4x4.TRS(
                new Vector3(p.position.x, p.position.y, -0.05f),
                Quaternion.identity,
                new Vector3(p.radius, p.radius, 1f)
            );

            Graphics.DrawMesh(_circleMesh, matrix, mat, 0, cam, 0, CreateColorBlock(color));
        }
    }

    private void DrawArenaBorderMesh(Material mat, Camera cam)
    {
        SimulationArena arena = _sim.Arena;
        float t = gridLineThickness;

        DrawQuadWorld(mat, cam, new Vector3(arena.Center.x, arena.minBounds.y, 0.02f), new Vector3(arena.Width + t, t, 1f), arenaBorderColor);
        DrawQuadWorld(mat, cam, new Vector3(arena.Center.x, arena.maxBounds.y, 0.02f), new Vector3(arena.Width + t, t, 1f), arenaBorderColor);
        DrawQuadWorld(mat, cam, new Vector3(arena.minBounds.x, arena.Center.y, 0.02f), new Vector3(t, arena.Height + t, 1f), arenaBorderColor);
        DrawQuadWorld(mat, cam, new Vector3(arena.maxBounds.x, arena.Center.y, 0.02f), new Vector3(t, arena.Height + t, 1f), arenaBorderColor);
    }

    private void DrawGridAndSelectionMesh(Material mat, Camera cam)
    {
        float cellSize = Mathf.Max(0.01f, _sim.ParticleRadius * Mathf.Max(1f, _sim.CellRadiusMultiplier));
        SimulationArena arena = _sim.Arena;

        int cols = Mathf.Max(1, Mathf.CeilToInt(arena.Width / cellSize));
        int rows = Mathf.Max(1, Mathf.CeilToInt(arena.Height / cellSize));

        if (cols * rows > 2500)
            return;

        int[,] cellCounts = new int[cols, rows];
        for (int i = 0; i < _sim.ParticleCount; i++)
        {
            Vector2 pos = _sim.Particles[i].position;
            int cx = Mathf.Clamp(Mathf.FloorToInt((pos.x - arena.minBounds.x) / cellSize), 0, cols - 1);
            int cy = Mathf.Clamp(Mathf.FloorToInt((pos.y - arena.minBounds.y) / cellSize), 0, rows - 1);
            cellCounts[cx, cy]++;
        }

        int selCx = -1, selCy = -1;
        if (_selectedParticleId >= 0 && _selectedParticleId < _sim.ParticleCount)
        {
            Vector2 sPos = _sim.Particles[_selectedParticleId].position;
            selCx = Mathf.Clamp(Mathf.FloorToInt((sPos.x - arena.minBounds.x) / cellSize), 0, cols - 1);
            selCy = Mathf.Clamp(Mathf.FloorToInt((sPos.y - arena.minBounds.y) / cellSize), 0, rows - 1);
        }

        if (showOccupiedCells || (showSelectedParticleNeighbors && selCx >= 0))
        {
            for (int y = 0; y < rows; y++)
            {
                for (int x = 0; x < cols; x++)
                {
                    bool isSelectedNeighborhood = showSelectedParticleNeighbors && selCx >= 0 &&
                        Mathf.Abs(x - selCx) <= 1 && Mathf.Abs(y - selCy) <= 1;

                    float cxPos = arena.minBounds.x + (x + 0.5f) * cellSize;
                    float cyPos = arena.minBounds.y + (y + 0.5f) * cellSize;

                    if (isSelectedNeighborhood)
                    {
                        DrawQuadWorld(mat, cam, new Vector3(cxPos, cyPos, 0.01f), new Vector3(cellSize * 0.96f, cellSize * 0.96f, 1f), selectedCellColor);
                    }
                    else if (showOccupiedCells && cellCounts[x, y] > 0)
                    {
                        DrawQuadWorld(mat, cam, new Vector3(cxPos, cyPos, 0.01f), new Vector3(cellSize * 0.96f, cellSize * 0.96f, 1f), occupiedCellColor);
                    }
                }
            }
        }

        if (showGrid)
        {
            float thin = Mathf.Max(0.004f, gridLineThickness * 0.5f);

            for (int x = 1; x < cols; x++)
            {
                float px = arena.minBounds.x + x * cellSize;
                DrawQuadWorld(mat, cam, new Vector3(px, arena.Center.y, 0.015f), new Vector3(thin, arena.Height, 1f), gridLineColor);
            }

            for (int y = 1; y < rows; y++)
            {
                float py = arena.minBounds.y + y * cellSize;
                DrawQuadWorld(mat, cam, new Vector3(arena.Center.x, py, 0.015f), new Vector3(arena.Width, thin, 1f), gridLineColor);
            }
        }
    }

    private void DrawQuadWorld(Material mat, Camera cam, Vector3 position, Vector3 scale, Color color)
    {
        Matrix4x4 matrix = Matrix4x4.TRS(position, Quaternion.identity, scale);
        Graphics.DrawMesh(_quadMesh, matrix, mat, 0, cam, 0, CreateColorBlock(color));
    }

    private static MaterialPropertyBlock CreateColorBlock(Color color)
    {
        MaterialPropertyBlock block = new MaterialPropertyBlock();
        block.SetColor("_Color", color);
        block.SetColor("_BaseColor", color);
        return block;
    }

    private void CreateMeshesAndMaterials()
    {
        _circleMesh = new Mesh { name = "UnitCircleMesh" };
        int vertsCount = circleSegments + 1;
        Vector3[] vertices = new Vector3[vertsCount];
        vertices[0] = Vector3.zero;

        for (int i = 0; i < circleSegments; i++)
        {
            float angle = (i / (float)circleSegments) * Mathf.PI * 2f;
            vertices[i + 1] = new Vector3(Mathf.Cos(angle), Mathf.Sin(angle), 0f);
        }

        int[] triangles = new int[circleSegments * 3];
        for (int i = 0; i < circleSegments; i++)
        {
            int next = (i + 1) % circleSegments;
            triangles[i * 3] = 0;
            triangles[i * 3 + 1] = next + 1;
            triangles[i * 3 + 2] = i + 1;
        }

        _circleMesh.vertices = vertices;
        _circleMesh.triangles = triangles;
        _circleMesh.RecalculateNormals();

        _quadMesh = new Mesh { name = "UnitQuadMesh" };
        _quadMesh.vertices = new[]
        {
            new Vector3(-0.5f, -0.5f, 0f),
            new Vector3(0.5f, -0.5f, 0f),
            new Vector3(0.5f, 0.5f, 0f),
            new Vector3(-0.5f, 0.5f, 0f)
        };
        _quadMesh.triangles = new[] { 0, 2, 1, 0, 3, 2 };
        _quadMesh.RecalculateNormals();

        Shader shader = Shader.Find("Universal Render Pipeline/Unlit")
                        ?? Shader.Find("Unlit/Color")
                        ?? Shader.Find("Sprites/Default");

        if (shader != null)
        {
            _runtimeParticleMat = new Material(shader);
            _runtimeOverlayMat = new Material(shader);
        }
    }

    private void OnGUI()
    {
        if (!showHud || _sim == null)
            return;

        float fps = _smoothedFrameTimeMs > 0.001f ? 1000f / _smoothedFrameTimeMs : 0f;

        GUILayout.BeginArea(new Rect(12f, 12f, 340f, 415f), GUI.skin.box);
        GUILayout.Label("<b>Simulador 2D de Colisões (GPU/CPU)</b>");
        GUILayout.Label($"Estratégia: {_sim.ActiveCollisionMode} | Célula: {_sim.CellRadiusMultiplier:0.#}r");
        GUILayout.Label($"Partículas: {_sim.ParticleCount:N0} | Candidatos: {_sim.LastCandidatePairs:N0}");
        GUILayout.Label($"Colisões: {_sim.LastCollisionCount:N0} | Etapa Colisão: {_sim.LastCollisionStepMs:0.00} ms");
        GUILayout.Label($"Frame Time: {_smoothedFrameTimeMs:0.00} ms ({fps:0.0} FPS)");

        if (_selectedParticleId >= 0)
            GUILayout.Label($"Selecionada: #{_selectedParticleId} | Vizinhos: {_selectedNeighbors.Count}");
        else
            GUILayout.Label("Selecionada: nenhuma (clique na arena)");

        GUILayout.Space(6f);
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Força Bruta")) _sim.SetCollisionMode(SimulationManager.CollisionStrategyMode.BruteForceCPU);
        if (GUILayout.Button("Grid CPU")) _sim.SetCollisionMode(SimulationManager.CollisionStrategyMode.UniformGridCPU);
        if (GUILayout.Button("Grid GPU")) _sim.SetCollisionMode(SimulationManager.CollisionStrategyMode.UniformGridGPU);
        GUILayout.EndHorizontal();

        GUILayout.BeginHorizontal();
        if (GUILayout.Button("2r")) _sim.SetCellRadiusMultiplier(2f);
        if (GUILayout.Button("3r")) _sim.SetCellRadiusMultiplier(3f);
        if (GUILayout.Button("4r")) _sim.SetCellRadiusMultiplier(4f);
        GUILayout.EndHorizontal();

        GUILayout.BeginHorizontal();
        if (GUILayout.Button(_sim.IsSimulating ? "Pausar" : "Continuar"))
            _sim.IsSimulating = !_sim.IsSimulating;
        if (GUILayout.Button("Reinicializar"))
            _sim.InitializeSimulation();
        GUILayout.EndHorizontal();

        if (_sim.ParticleCount != _lastSyncedParticleCount)
        {
            _lastSyncedParticleCount = _sim.ParticleCount;
            _particleCountInput = _sim.ParticleCount.ToString();
        }

        GUILayout.BeginHorizontal();
        GUILayout.Label("Qtd. Partículas:", GUILayout.Width(100f));
        _particleCountInput = GUILayout.TextField(_particleCountInput, GUILayout.Width(75f));
        if (GUILayout.Button("Aplicar"))
        {
            if (int.TryParse(_particleCountInput, out int parsedCount))
            {
                _sim.SetParticleCount(parsedCount);
                _lastSyncedParticleCount = _sim.ParticleCount;
                _particleCountInput = _sim.ParticleCount.ToString();
                _selectedParticleId = -1;
            }
        }
        GUILayout.EndHorizontal();

        if (_sim.ActiveCollisionMode == SimulationManager.CollisionStrategyMode.UniformGridGPU)
        {
            var grid = _sim.LastUniformGridStats;
            var transfer = _sim.LastNeighborTransferStats;
            var gpu = _sim.LastGpuStats;

            GUILayout.Label($"  Grid: {grid.GridBuildMs:0.00} ms | Vizinhos: {transfer.BuildRepresentationMs:0.00} ms");
            GUILayout.Label($"  CPU->GPU: {transfer.UploadToGpuMs:0.00} ms | GPU->CPU: {gpu.DownloadFromGpuMs:0.00} ms");
            GUILayout.Label($"  GPU Pipeline Total: {gpu.TotalGpuPipelineMs:0.00} ms");
        }

        GUILayout.Space(6f);
        showParticles = GUILayout.Toggle(showParticles, "Partículas");
        showGrid = GUILayout.Toggle(showGrid, "Uniform Grid");
        showOccupiedCells = GUILayout.Toggle(showOccupiedCells, "Células Ocupadas");
        showSelectedParticleNeighbors = GUILayout.Toggle(showSelectedParticleNeighbors, "Vizinhos da Selecionada");
        highlightCollisions = GUILayout.Toggle(highlightCollisions, "Destacar Colisões");

        GUILayout.EndArea();
    }
}