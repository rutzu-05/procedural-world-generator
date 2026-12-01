#ifndef TERRAIN_H
#define TERRAIN_H

#include "raylib.h"
#include <array>
#include <memory>
#include <vector>

struct Vector2D {
    float x;
    float y;
};

struct PlanetHit {
    float terrainRadius;
    float waterRadius;
    float flux;
    bool hasWater;
};

struct SurfaceProps {
    float terrainRadius;
    float waterRadius;
    float slope;
    float flux;
    float temp;
    float humidity;
    float forestDensity;
    bool hasWater;
};

struct PropInstanceLists {
    std::vector<Matrix> grass;
    std::vector<Matrix> flowers;
    std::vector<Matrix> bushes;
    std::vector<Matrix> reeds;
    std::vector<Matrix> rocks;
    std::vector<Matrix> oakTrunks;
    std::vector<Matrix> oakCanopies;
    std::vector<Matrix> pineTrunks;
    std::vector<Matrix> pineCanopies;
};

struct CameraFrustum {
    Vector3 camPos;
    Vector3 forward;
    Vector3 right;
    Vector3 up;
    float nx;
    float nzH;
    float ny;
    float nzV;
    float farDist;
    float camHorizonDist;
    float occluderRadius;
};

class Terrain {
public:
    // Protoplaneta cerrado (1 unidad = 1 metro): Radio = 10 km (~62.8 km de circunferencia)
    static constexpr float PLANET_RADIUS = 10000.0f;
    static constexpr float SEA_LEVEL = 0.0f;
    static constexpr int BASE_RES = 192;            // 6 x 192 x 192 celdas (~82 m/celda en la base)
    static constexpr int CHUNK_QUADS = 32;          // 32x32 quads por nodo LOD
    static constexpr int MAX_LOD_DEPTH = 8;         // Hojas mínimas ~61 m -> ~1.9 m/triángulo bajo los pies

private:
    struct FaceBasis {
        Vector3 forward;
        Vector3 right;
        Vector3 up;
    };

    struct QuadNode {
        int face;
        int depth;
        int ix;
        int iy;
        float uMin, uMax;
        float vMin, vMax;
        Vector3 centerWorld;
        float boundingRadius;

        bool hasTerrainMesh = false;
        Mesh terrainMesh = { 0 };
        bool hasWaterMesh = false;
        Mesh waterMesh = { 0 };

        bool isLeaf = true;
        std::array<std::unique_ptr<QuadNode>, 4> children;

        ~QuadNode() { unloadMeshes(); }
        void unloadMeshes();
    };

    struct TectonicPlate {
        Vector3 center;
        Vector3 driftDir;
        float baseElevation;
    };

    struct ImpactCrater {
        Vector3 center;
        float angularRadius;
        float depth;
    };

    unsigned int seed;
    float scale;
    float lodFactor;
    float minLandRatio;
    float actualLandPercent;

    int p[512];
    void initPermutationTable();
    float fade(float t) const;
    float lerp(float t, float a, float b) const;
    float grad3D(int hash, float x, float y, float z) const;
    float perlin3D(float x, float y, float z) const;
    float fbm3D(Vector3 pos, int octaves, float lacunarity, float gain) const;

    // Capa 1: Base geológica e hidrológica fija en RAM
    std::vector<float> baseTerrainH;
    std::vector<float> baseLakeH;
    std::vector<unsigned char> baseWet;
    std::vector<float> baseFlux;
    std::vector<TectonicPlate> plates;
    std::vector<ImpactCrater> craters;

    std::array<std::unique_ptr<QuadNode>, 6> roots;

    static FaceBasis getFaceBasis(int face);
    static Vector3 faceUvToDir(int face, float u, float v);
    static void dirToFaceUv(Vector3 dir, int& outFace, float& outU, float& outV);
    int baseIndex(int face, int x, int y) const {
        return (face * BASE_RES + y) * BASE_RES + x;
    }
    void getNeighborCells(int face, int x, int y, std::array<int, 8>& outIdx, int& outCount) const;

    void generateGeologicalBase();
    void calibrateLandPercentage();
    void runPriorityFlood();
    void filterSmallLakes();
    void runFlowAndErosion();

    void sampleBaseInterpolated(Vector3 dir, float& outBaseH, float& outLakeH, float& outWetWeight, float& outFlux) const;
    float evaluateMicroDetail(Vector3 dir, float baseH, float flux) const;
    Color computeBiomeColor(Vector3 dir, float hAboveSea, float slope, float flux, bool hasWater, bool isLake) const;
    Color computeVertexClimate(Vector3 dir, float hAboveSea, float slope, float flux) const;

    mutable int lastDrawnChunks = 0;
    mutable int lastCulledChunks = 0;

    std::unique_ptr<QuadNode> createNode(int face, int depth, int ix, int iy, float uMin, float uMax, float vMin, float vMax);
    void buildNodeMeshes(QuadNode& node);
    void updateNodeRecursive(QuadNode& node, Vector3 cameraPos, int& budget);
    bool isNodeVisible(const QuadNode& node, const CameraFrustum* frustum) const;
    void collectVisibleNodes(const QuadNode& node, bool drawWaterPass, const CameraFrustum* frustum, std::vector<const QuadNode*>& outNodes) const;
    void drawNodeRecursive(const QuadNode& node, Material terrainMat, Material waterMat, bool drawWaterPass, const CameraFrustum* frustum) const;
    void countStatsRecursive(const QuadNode& node, int& outChunks, int& outWaterChunks) const;

public:
    Terrain(unsigned int s, float sc, float minLand = 0.62f);
    ~Terrain();

    static CameraFrustum buildFrustum(const Camera3D& cam, float aspect, float farDist);

    void update(Vector3 cameraPosition);
    void drawTerrain(Material terrainMaterial) const;
    void drawTerrain(Material terrainMaterial, const CameraFrustum& frustum) const;
    void drawWater(Material waterMaterial) const;
    void drawWater(Material waterMaterial, const CameraFrustum& frustum) const;

    int getLastDrawnChunksCount() const { return lastDrawnChunks; }
    int getLastCulledChunksCount() const { return lastCulledChunks; }

    PlanetHit sampleAtDirection(Vector3 dir) const;
    SurfaceProps sampleSurfaceProps(Vector3 dir) const;
    float getRadiusAt(Vector3 worldPos) const;
    Vector2D calculateTangentGradient(Vector3 worldPos, Vector3 eastDir, Vector3 northDir) const;
    float getSlopeAt(Vector3 worldPos) const;

    // Recolecta instancias deterministas de hierba, flores, rocas y árboles según reglas ecológicas
    void gatherNearbyProps(Vector3 focusPos, PropInstanceLists& outProps) const;

    // Genera un mapamundi equirectangular 2D desde la base geológica del planeta
    Image generateWorldMapImage(int width, int height) const;

    int getLoadedChunksCount() const;
    float getEstimatedVRAMUsageMB() const;
    float getBaseRAMUsageMB() const;
    float getLandPercentage() const { return actualLandPercent; }
    void setLodFactor(float factor) { lodFactor = factor; }
    void setMinLandRatio(float ratio) { minLandRatio = ratio; }
    void setConfig(unsigned int s, float sc);
    Vector3 findScenicSpawnDirection() const;
};

#endif
