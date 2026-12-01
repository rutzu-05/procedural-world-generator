#include "Terrain.h"
#include "raymath.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>

namespace {
constexpr float PI_F = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float smoothstepf(float edge0, float edge1, float x) {
    float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline Color lerpColor(Color a, Color b, float t) {
    t = clampf(t, 0.0f, 1.0f);
    return Color{
        static_cast<unsigned char>(a.r + (b.r - a.r) * t),
        static_cast<unsigned char>(a.g + (b.g - a.g) * t),
        static_cast<unsigned char>(a.b + (b.b - a.b) * t),
        255
    };
}
} // namespace

void Terrain::QuadNode::unloadMeshes() {
    if (hasTerrainMesh) {
        UnloadMesh(terrainMesh);
        terrainMesh = { 0 };
        hasTerrainMesh = false;
    }
    if (hasWaterMesh) {
        UnloadMesh(waterMesh);
        waterMesh = { 0 };
        hasWaterMesh = false;
    }
}

Terrain::Terrain(unsigned int s, float sc, float minLand)
    : seed(s), scale(sc), lodFactor(2.4f), minLandRatio(minLand), actualLandPercent(62.0f) {
    initPermutationTable();
    generateGeologicalBase();

    for (int f = 0; f < 6; ++f) {
        roots[f] = createNode(f, 0, 0, 0, -1.0f, 1.0f, -1.0f, 1.0f);
    }
}

Terrain::~Terrain() = default;

void Terrain::initPermutationTable() {
    for (int i = 0; i < 256; i++) p[i] = i;

    unsigned int state = seed;
    auto nextRandom = [&]() -> unsigned int {
        state = state * 1664525u + 1013904223u;
        return state;
    };

    for (int i = 255; i > 0; i--) {
        int j = static_cast<int>(nextRandom() % static_cast<unsigned int>(i + 1));
        int temp = p[i];
        p[i] = p[j];
        p[j] = temp;
    }

    for (int i = 0; i < 256; i++) {
        p[256 + i] = p[i];
    }
}

float Terrain::fade(float t) const {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

float Terrain::lerp(float t, float a, float b) const {
    return a + t * (b - a);
}

float Terrain::grad3D(int hash, float x, float y, float z) const {
    int h = hash & 15;
    float u = (h < 8) ? x : y;
    float v = (h < 4) ? y : ((h == 12 || h == 14) ? x : z);
    return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v);
}

float Terrain::perlin3D(float x, float y, float z) const {
    float fx = std::floor(x);
    float fy = std::floor(y);
    float fz = std::floor(z);

    int X = static_cast<int>(fx) & 255;
    int Y = static_cast<int>(fy) & 255;
    int Z = static_cast<int>(fz) & 255;

    x -= fx;
    y -= fy;
    z -= fz;

    float u = fade(x);
    float v = fade(y);
    float w = fade(z);

    int A = p[X] + Y;
    int AA = p[A] + Z;
    int AB = p[A + 1] + Z;
    int B = p[X + 1] + Y;
    int BA = p[B] + Z;
    int BB = p[B + 1] + Z;

    return lerp(
        w,
        lerp(v,
             lerp(u, grad3D(p[AA], x, y, z), grad3D(p[BA], x - 1, y, z)),
             lerp(u, grad3D(p[AB], x, y - 1, z), grad3D(p[BB], x - 1, y - 1, z))),
        lerp(v,
             lerp(u, grad3D(p[AA + 1], x, y, z - 1), grad3D(p[BA + 1], x - 1, y, z - 1)),
             lerp(u, grad3D(p[AB + 1], x, y - 1, z - 1), grad3D(p[BB + 1], x - 1, y - 1, z - 1)))
    );
}

float Terrain::fbm3D(Vector3 pos, int octaves, float lacunarity, float gain) const {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += perlin3D(pos.x * freq, pos.y * freq, pos.z * freq) * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

Terrain::FaceBasis Terrain::getFaceBasis(int face) {
    switch (face) {
        case 0: return { {  1, 0, 0 }, {  0, 0,-1 }, { 0, 1, 0 } }; // +X
        case 1: return { { -1, 0, 0 }, {  0, 0, 1 }, { 0, 1, 0 } }; // -X
        case 2: return { {  0, 1, 0 }, {  1, 0, 0 }, { 0, 0,-1 } }; // +Y
        case 3: return { {  0,-1, 0 }, {  1, 0, 0 }, { 0, 0, 1 } }; // -Y
        case 4: return { {  0, 0, 1 }, {  1, 0, 0 }, { 0, 1, 0 } }; // +Z
        default:return { {  0, 0,-1 }, { -1, 0, 0 }, { 0, 1, 0 } }; // -Z
    }
}

Vector3 Terrain::faceUvToDir(int face, float u, float v) {
    FaceBasis b = getFaceBasis(face);
    float tu = std::tan(u * (PI_F * 0.25f));
    float tv = std::tan(v * (PI_F * 0.25f));
    Vector3 p = {
        b.forward.x + tu * b.right.x + tv * b.up.x,
        b.forward.y + tu * b.right.y + tv * b.up.y,
        b.forward.z + tu * b.right.z + tv * b.up.z
    };
    return Vector3Normalize(p);
}

void Terrain::dirToFaceUv(Vector3 dir, int& outFace, float& outU, float& outV) {
    float ax = std::abs(dir.x);
    float ay = std::abs(dir.y);
    float az = std::abs(dir.z);

    if (ax >= ay && ax >= az) {
        outFace = (dir.x >= 0.0f) ? 0 : 1;
    } else if (ay >= ax && ay >= az) {
        outFace = (dir.y >= 0.0f) ? 2 : 3;
    } else {
        outFace = (dir.z >= 0.0f) ? 4 : 5;
    }

    FaceBasis b = getFaceBasis(outFace);
    float major = Vector3DotProduct(dir, b.forward);
    float rDot = Vector3DotProduct(dir, b.right);
    float uDot = Vector3DotProduct(dir, b.up);

    outU = clampf(std::atan2(rDot, major) * (4.0f / PI_F), -1.0f, 1.0f);
    outV = clampf(std::atan2(uDot, major) * (4.0f / PI_F), -1.0f, 1.0f);
}

void Terrain::getNeighborCells(int face, int x, int y, std::array<int, 8>& outIdx, int& outCount) const {
    outCount = 0;
    const float cellStep = 2.0f / static_cast<float>(BASE_RES);
    const float uCenter = -1.0f + (static_cast<float>(x) + 0.5f) * cellStep;
    const float vCenter = -1.0f + (static_cast<float>(y) + 0.5f) * cellStep;
    const int selfIdx = baseIndex(face, x, y);

    static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

    for (int k = 0; k < 8; ++k) {
        int nx = x + dx[k];
        int ny = y + dy[k];
        int nf = face;

        if (nx < 0 || nx >= BASE_RES || ny < 0 || ny >= BASE_RES) {
            float nu = uCenter + static_cast<float>(dx[k]) * cellStep;
            float nv = vCenter + static_cast<float>(dy[k]) * cellStep;
            Vector3 d = faceUvToDir(face, nu, nv);
            float mappedU, mappedV;
            dirToFaceUv(d, nf, mappedU, mappedV);
            nx = std::clamp(static_cast<int>((mappedU + 1.0f) * 0.5f * BASE_RES), 0, BASE_RES - 1);
            ny = std::clamp(static_cast<int>((mappedV + 1.0f) * 0.5f * BASE_RES), 0, BASE_RES - 1);
        }

        int idx = baseIndex(nf, nx, ny);
        if (idx == selfIdx) continue;

        bool dup = false;
        for (int j = 0; j < outCount; ++j) {
            if (outIdx[j] == idx) {
                dup = true;
                break;
            }
        }
        if (!dup) outIdx[outCount++] = idx;
    }
}

void Terrain::generateGeologicalBase() {
    const int totalCells = 6 * BASE_RES * BASE_RES;
    baseTerrainH.assign(totalCells, 0.0f);
    baseLakeH.assign(totalCells, 0.0f);
    baseWet.assign(totalCells, 0);
    baseFlux.assign(totalCells, 0.0f);

    unsigned int rngState = seed ^ 0x9E3779B9u;
    auto rand01 = [&]() -> float {
        rngState = rngState * 1664525u + 1013904223u;
        return static_cast<float>(rngState >> 8) / 16777216.0f;
    };
    auto randUnitSphere = [&]() -> Vector3 {
        float z = rand01() * 2.0f - 1.0f;
        float phi = rand01() * 2.0f * PI_F;
        float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        return Vector3{ r * std::cos(phi), z, r * std::sin(phi) };
    };

    // 1. 18 placas tectónicas (costas más bajas y suaves: continentes en +4..+18m, océanos en -35..-55m)
    plates.clear();
    const int numPlates = 18;
    for (int i = 0; i < numPlates; ++i) {
        Vector3 c = randUnitSphere();
        Vector3 rawV = randUnitSphere();
        Vector3 tangentV = Vector3Subtract(rawV, Vector3Scale(c, Vector3DotProduct(rawV, c)));
        if (Vector3Length(tangentV) > 0.001f) tangentV = Vector3Normalize(tangentV);
        float elev = (rand01() < 0.34f) ? (-32.0f - rand01() * 24.0f) : (4.0f + rand01() * 14.0f);
        plates.push_back(TectonicPlate{ c, tangentV, elev });
    }

    // 2. 6 cráteres grandes (algunos en tierra firme formando lagos de cráter)
    craters.clear();
    const int numCraters = 6;
    for (int i = 0; i < numCraters; ++i) {
        Vector3 c = randUnitSphere();
        float angR = 0.05f + rand01() * 0.05f;
        float depth = 24.0f + rand01() * 28.0f;
        craters.push_back(ImpactCrater{ c, angR, depth });
    }

    // 3. Relieve base: costas suaves, amplias llanuras bajas, redes de valles y cordilleras definidas
    const float freqScale = scale * 2.8f;
    for (int f = 0; f < 6; ++f) {
        for (int y = 0; y < BASE_RES; ++y) {
            float v = -1.0f + (static_cast<float>(y) + 0.5f) * (2.0f / BASE_RES);
            for (int x = 0; x < BASE_RES; ++x) {
                float u = -1.0f + (static_cast<float>(x) + 0.5f) * (2.0f / BASE_RES);
                Vector3 dir = faceUvToDir(f, u, v);

                Vector3 warp = {
                    fbm3D(Vector3Scale(dir, 2.1f * freqScale), 3, 2.0f, 0.5f),
                    fbm3D(Vector3Add(Vector3Scale(dir, 2.1f * freqScale), Vector3{ 17.3f, 5.1f, 9.7f }), 3, 2.0f, 0.5f),
                    fbm3D(Vector3Add(Vector3Scale(dir, 2.1f * freqScale), Vector3{ 41.2f, 23.4f, 11.8f }), 3, 2.0f, 0.5f)
                };
                Vector3 wDir = Vector3Normalize(Vector3Add(dir, Vector3Scale(warp, 0.22f)));

                int p1 = 0, p2 = 1;
                float d1 = 1e9f, d2 = 1e9f;
                for (int i = 0; i < numPlates; ++i) {
                    float dist = Vector3Distance(wDir, plates[i].center);
                    if (dist < d1) {
                        d2 = d1; p2 = p1;
                        d1 = dist; p1 = i;
                    } else if (dist < d2) {
                        d2 = dist; p2 = i;
                    }
                }

                float borderDist = d2 - d1;
                // Transición continental ancha para generar plataformas costeras y bahías suaves
                float plateBlend = smoothstepf(0.0f, 0.26f, borderDist);
                float crustElev = lerp(plateBlend, 0.5f * (plates[p1].baseElevation + plates[p2].baseElevation), plates[p1].baseElevation);

                // Llanuras bajas onduladas (+-7 m)
                float broadPlains = fbm3D(Vector3Scale(wDir, 3.0f * freqScale), 3, 2.0f, 0.45f) * 14.0f;

                // Redes de valles amplios que descienden hacia el mar
                float valleyNoise = fbm3D(Vector3Add(Vector3Scale(wDir, 4.0f * freqScale), Vector3{ 31.4f, 12.1f, 7.8f }), 3, 2.0f, 0.5f);
                float valleyMask = 1.0f - smoothstepf(0.0f, 0.17f, std::abs(valleyNoise));
                float valleyCarve = -14.0f * valleyMask * smoothstepf(-2.0f, 20.0f, crustElev + broadPlains);

                // Cordilleras tectónicas definidas en fronteras convergentes
                Vector3 normal12 = Vector3Subtract(plates[p2].center, plates[p1].center);
                if (Vector3Length(normal12) > 0.0001f) normal12 = Vector3Normalize(normal12);
                float convergence = Vector3DotProduct(Vector3Subtract(plates[p1].driftDir, plates[p2].driftDir), normal12);
                float borderFactor = std::exp(-borderDist * 11.0f);

                float tectonicRelief = 0.0f;
                if (convergence > 0.06f) {
                    float ridge = 1.0f - std::abs(fbm3D(Vector3Scale(wDir, 7.0f * freqScale), 4, 2.1f, 0.5f));
                    tectonicRelief = borderFactor * convergence * (120.0f + 170.0f * ridge * ridge);
                } else if (convergence < -0.15f) {
                    tectonicRelief = borderFactor * (convergence + 0.15f) * 42.0f;
                }

                // Macizos montañosos puntuales en el interior (dejan grandes valles y llanuras abiertas)
                float massifMask = smoothstepf(0.28f, 0.62f, fbm3D(Vector3Add(Vector3Scale(wDir, 2.5f * freqScale), Vector3{ 12.0f, 4.0f, 8.0f }), 2, 2.0f, 0.5f) + 0.5f);
                float ridge2 = 1.0f - std::abs(fbm3D(Vector3Scale(wDir, 5.5f * freqScale), 3, 2.0f, 0.5f));
                float inlandMassifs = massifMask * std::pow(clampf(ridge2, 0.0f, 1.0f), 2.1f) * 115.0f * smoothstepf(2.0f, 18.0f, crustElev);

                float h = crustElev + broadPlains + valleyCarve + tectonicRelief + inlandMassifs;

                for (const auto& cr : craters) {
                    float cosAng = clampf(Vector3DotProduct(dir, cr.center), -1.0f, 1.0f);
                    float ang = std::acos(cosAng);
                    float r = ang / cr.angularRadius;
                    if (r < 1.65f) {
                        if (r < 1.0f) {
                            h += (r * r - 1.0f) * cr.depth;
                        }
                        float rimDist = (r - 1.02f) / 0.20f;
                        h += std::exp(-rimDist * rimDist) * (cr.depth * 0.45f);
                    }
                }

                baseTerrainH[baseIndex(f, x, y)] = h;
            }
        }
    }

    // 4. Calibrar nivel del mar para garantizar >= minLandRatio (62% tierra firme) y costas suaves
    calibrateLandPercentage();

    // 5. Hidrología real y filtro de minilagos
    runFlowAndErosion();
    runPriorityFlood();
    filterSmallLakes();

    auto countLand = [&]() -> int {
        int c = 0;
        for (int i = 0; i < totalCells; ++i) {
            if (baseTerrainH[i] >= SEA_LEVEL && !baseWet[i]) c++;
        }
        return c;
    };

    int landCount = countLand();
    float minLandCells = minLandRatio * static_cast<float>(totalCells);

    // Si la erosión o los lagos dejaron menos tierra firme que minLandRatio, reajustar nivel del mar y recalcular lagos
    if (static_cast<float>(landCount) < minLandCells) {
        std::vector<float> dryHeights;
        dryHeights.reserve(totalCells);
        for (int i = 0; i < totalCells; ++i) {
            if (!baseWet[i] || baseTerrainH[i] < SEA_LEVEL) {
                dryHeights.push_back(baseTerrainH[i]);
            }
        }
        if (!dryHeights.empty()) {
            size_t targetLandCount = static_cast<size_t>(std::ceil((minLandRatio + 0.015f) * static_cast<float>(totalCells)));
            size_t needFromPool = std::min(dryHeights.size() - 1, targetLandCount);
            size_t waterIdx = dryHeights.size() - 1 - needFromPool;
            std::nth_element(dryHeights.begin(), dryHeights.begin() + waterIdx, dryHeights.end());
            float uplift = std::max(0.0f, -dryHeights[waterIdx] + 0.25f);
            if (uplift > 0.001f) {
                for (int i = 0; i < totalCells; ++i) {
                    baseTerrainH[i] += uplift;
                }
                runPriorityFlood();
                filterSmallLakes();
                landCount = countLand();
            }
        }
    }

    actualLandPercent = 100.0f * static_cast<float>(landCount) / static_cast<float>(totalCells);
}

void Terrain::calibrateLandPercentage() {
    const int totalCells = 6 * BASE_RES * BASE_RES;
    std::vector<float> sorted = baseTerrainH;

    // Queremos al menos minLandRatio (p.ej. 0.62) por encima de SEA_LEVEL tras erosión/lagos
    const float targetWaterMin = 1.0f - 0.78f;                 // 22% océano mínimo
    const float targetWaterMax = 1.0f - (minLandRatio + 0.08f); // margen extra para erosión costera y lagos

    size_t idxMaxWater = static_cast<size_t>(totalCells * targetWaterMax);
    std::nth_element(sorted.begin(), sorted.begin() + idxMaxWater, sorted.end());
    float hAtMaxWater = sorted[idxMaxWater];

    size_t idxMinWater = static_cast<size_t>(totalCells * targetWaterMin);
    std::nth_element(sorted.begin(), sorted.begin() + idxMinWater, sorted.end());
    float hAtMinWater = sorted[idxMinWater];

    float shift = 0.0f;
    if (hAtMaxWater > -0.5f) {
        shift = -(hAtMaxWater + 0.5f);
    } else if (hAtMaxWater < -0.5f) {
        // Demasiado océano: elevar continentes sin perder el océano mínimo
        float maxUpShift = std::max(0.0f, -(hAtMinWater + 2.0f));
        shift = std::min(-(hAtMaxWater + 0.5f), maxUpShift);
    }
    if (hAtMinWater + shift < -8.0f) {
        shift = -(hAtMinWater + 5.0f);
    }

    for (int i = 0; i < totalCells; ++i) {
        float h = baseTerrainH[i] + shift;

        // Plataforma costera amplia (0..42m): playas suaves arriba, caída limpia bajo el agua (evita Z-fighting)
        if (h > 0.0f && h < 42.0f) {
            h = 42.0f * std::pow(h / 42.0f, 1.58f);
        } else if (h < 0.0f) {
            // Separar el lecho marino del plano de agua rápidamente manteniendo continuidad en 0.0 m
            h = h - 0.85f * (1.0f - std::exp(h * 1.8f));
        }
        baseTerrainH[i] = h;
    }
}

void Terrain::runPriorityFlood() {
    const int totalCells = 6 * BASE_RES * BASE_RES;
    std::vector<unsigned char> visited(totalCells, 0);
    std::vector<float> flooded(totalCells, 0.0f);

    struct Node {
        float h;
        int idx;
        bool operator>(const Node& other) const { return h > other.h; }
    };
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;

    int lowestIdx = 0;
    float lowestH = 1e9f;
    bool seededOcean = false;

    for (int i = 0; i < totalCells; ++i) {
        if (baseTerrainH[i] < lowestH) {
            lowestH = baseTerrainH[i];
            lowestIdx = i;
        }
        if (baseTerrainH[i] <= SEA_LEVEL) {
            visited[i] = 1;
            flooded[i] = SEA_LEVEL;
            pq.push(Node{ SEA_LEVEL, i });
            seededOcean = true;
        }
    }

    if (!seededOcean) {
        visited[lowestIdx] = 1;
        flooded[lowestIdx] = baseTerrainH[lowestIdx];
        pq.push(Node{ baseTerrainH[lowestIdx], lowestIdx });
    }

    const int cellsPerFace = BASE_RES * BASE_RES;
    std::array<int, 8> neighbors;
    int nCount = 0;

    while (!pq.empty()) {
        Node curr = pq.top();
        pq.pop();

        int face = curr.idx / cellsPerFace;
        int rem = curr.idx % cellsPerFace;
        int y = rem / BASE_RES;
        int x = rem % BASE_RES;

        getNeighborCells(face, x, y, neighbors, nCount);
        for (int k = 0; k < nCount; ++k) {
            int nIdx = neighbors[k];
            if (visited[nIdx]) continue;
            visited[nIdx] = 1;

            float nH = std::max(baseTerrainH[nIdx], curr.h);
            flooded[nIdx] = nH;
            pq.push(Node{ nH, nIdx });
        }
    }

    for (int i = 0; i < totalCells; ++i) {
        if (flooded[i] > baseTerrainH[i] + 0.5f) {
            baseWet[i] = 1;
            baseLakeH[i] = flooded[i];
        } else {
            baseWet[i] = 0;
            baseLakeH[i] = baseTerrainH[i];
        }
    }
}

void Terrain::filterSmallLakes() {
    const int totalCells = 6 * BASE_RES * BASE_RES;
    const int cellsPerFace = BASE_RES * BASE_RES;
    std::vector<unsigned char> checked(totalCells, 0);
    std::vector<int> component;
    std::vector<int> queueBuf;
    std::array<int, 8> neighbors;
    int nCount = 0;

    for (int i = 0; i < totalCells; ++i) {
        if (!baseWet[i] || checked[i]) continue;

        if (baseLakeH[i] <= SEA_LEVEL + 0.5f) {
            checked[i] = 1;
            continue;
        }

        component.clear();
        queueBuf.clear();
        queueBuf.push_back(i);
        checked[i] = 1;

        float maxDepth = 0.0f;
        for (size_t q = 0; q < queueBuf.size(); ++q) {
            int curr = queueBuf[q];
            component.push_back(curr);
            float depth = baseLakeH[curr] - baseTerrainH[curr];
            if (depth > maxDepth) maxDepth = depth;

            int face = curr / cellsPerFace;
            int rem = curr % cellsPerFace;
            int y = rem / BASE_RES;
            int x = rem % BASE_RES;

            getNeighborCells(face, x, y, neighbors, nCount);
            for (int k = 0; k < nCount; ++k) {
                int nIdx = neighbors[k];
                if (!checked[nIdx] && baseWet[nIdx] && baseLakeH[nIdx] > SEA_LEVEL + 0.5f) {
                    checked[nIdx] = 1;
                    queueBuf.push_back(nIdx);
                }
            }
        }

        // Solo conservar grandes lagos profundos (>= 20 celdas y >= 8 m)
        if (component.size() < 20 || maxDepth < 8.0f) {
            for (int idx : component) {
                baseWet[idx] = 0;
                baseLakeH[idx] = baseTerrainH[idx];
            }
        }
    }
}

void Terrain::runFlowAndErosion() {
    const int totalCells = 6 * BASE_RES * BASE_RES;
    const int cellsPerFace = BASE_RES * BASE_RES;

    std::vector<int> order(totalCells);
    for (int i = 0; i < totalCells; ++i) order[i] = i;

    std::vector<float> nextH(totalCells);
    std::array<int, 8> neighbors;
    int nCount = 0;

    for (int iter = 0; iter < 6; ++iter) {
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return baseTerrainH[a] > baseTerrainH[b];
        });

        std::fill(baseFlux.begin(), baseFlux.end(), 1.0f);
        nextH = baseTerrainH;

        for (int idx : order) {
            if (baseTerrainH[idx] <= SEA_LEVEL) continue;

            int face = idx / cellsPerFace;
            int rem = idx % cellsPerFace;
            int y = rem / BASE_RES;
            int x = rem % BASE_RES;

            getNeighborCells(face, x, y, neighbors, nCount);

            int bestN = -1;
            float bestDrop = 0.0f;
            float avgNeighborH = 0.0f;

            for (int k = 0; k < nCount; ++k) {
                int nIdx = neighbors[k];
                avgNeighborH += baseTerrainH[nIdx];
                float drop = baseTerrainH[idx] - baseTerrainH[nIdx];
                if (drop > bestDrop) {
                    bestDrop = drop;
                    bestN = nIdx;
                }
            }

            if (bestN >= 0) {
                baseFlux[bestN] += baseFlux[idx];
                float fluxFactor = std::min(std::sqrt(baseFlux[idx]), 28.0f);
                float slopeTerm = std::min(bestDrop, 26.0f);
                float carve = 0.055f * fluxFactor * std::sqrt(slopeTerm);
                carve = std::min(carve, bestDrop * 0.45f);
                nextH[idx] -= carve;
            }

            if (nCount > 0) {
                avgNeighborH /= static_cast<float>(nCount);
                if (bestDrop > 38.0f) {
                    nextH[idx] = lerp(0.15f, nextH[idx], avgNeighborH);
                }
            }
        }

        baseTerrainH = nextH;
    }

    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return baseTerrainH[a] > baseTerrainH[b];
    });
    std::fill(baseFlux.begin(), baseFlux.end(), 1.0f);
    for (int idx : order) {
        if (baseTerrainH[idx] <= SEA_LEVEL) continue;
        int face = idx / cellsPerFace;
        int rem = idx % cellsPerFace;
        int y = rem / BASE_RES;
        int x = rem % BASE_RES;
        getNeighborCells(face, x, y, neighbors, nCount);
        int bestN = -1;
        float bestDrop = 0.0f;
        for (int k = 0; k < nCount; ++k) {
            float drop = baseTerrainH[idx] - baseTerrainH[neighbors[k]];
            if (drop > bestDrop) {
                bestDrop = drop;
                bestN = neighbors[k];
            }
        }
        if (bestN >= 0) baseFlux[bestN] += baseFlux[idx];
    }
}

void Terrain::sampleBaseInterpolated(Vector3 dir, float& outBaseH, float& outLakeH, float& outWetWeight, float& outFlux) const {
    int face;
    float u, v;
    dirToFaceUv(dir, face, u, v);

    float gx = ((u + 1.0f) * 0.5f) * static_cast<float>(BASE_RES) - 0.5f;
    float gy = ((v + 1.0f) * 0.5f) * static_cast<float>(BASE_RES) - 0.5f;

    int x0 = static_cast<int>(std::floor(gx));
    int y0 = static_cast<int>(std::floor(gy));
    float tx = gx - static_cast<float>(x0);
    float ty = gy - static_cast<float>(y0);

    auto fetchCell = [&](int ix, int iy) -> int {
        if (ix >= 0 && ix < BASE_RES && iy >= 0 && iy < BASE_RES) {
            return baseIndex(face, ix, iy);
        }
        float cellStep = 2.0f / static_cast<float>(BASE_RES);
        float nu = -1.0f + (static_cast<float>(ix) + 0.5f) * cellStep;
        float nv = -1.0f + (static_cast<float>(iy) + 0.5f) * cellStep;
        Vector3 nd = faceUvToDir(face, nu, nv);
        int nf;
        float mu, mv;
        dirToFaceUv(nd, nf, mu, mv);
        int mx = std::clamp(static_cast<int>((mu + 1.0f) * 0.5f * BASE_RES), 0, BASE_RES - 1);
        int my = std::clamp(static_cast<int>((mv + 1.0f) * 0.5f * BASE_RES), 0, BASE_RES - 1);
        return baseIndex(nf, mx, my);
    };

    int i00 = fetchCell(x0, y0);
    int i10 = fetchCell(x0 + 1, y0);
    int i01 = fetchCell(x0, y0 + 1);
    int i11 = fetchCell(x0 + 1, y0 + 1);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    outBaseH = baseTerrainH[i00] * w00 + baseTerrainH[i10] * w10 + baseTerrainH[i01] * w01 + baseTerrainH[i11] * w11;
    outFlux  = baseFlux[i00] * w00 + baseFlux[i10] * w10 + baseFlux[i01] * w01 + baseFlux[i11] * w11;

    float wetSum = 0.0f;
    float lakeSum = 0.0f;
    auto accumWet = [&](int idx, float w) {
        if (baseWet[idx]) {
            wetSum += w;
            lakeSum += baseLakeH[idx] * w;
        }
    };
    accumWet(i00, w00);
    accumWet(i10, w10);
    accumWet(i01, w01);
    accumWet(i11, w11);

    outWetWeight = wetSum;
    outLakeH = (wetSum > 0.001f) ? (lakeSum / wetSum) : outBaseH;
}

float Terrain::evaluateMicroDetail(Vector3 dir, float baseH, float flux) const {
    float mountainBoost = smoothstepf(28.0f, 130.0f, baseH);
    float amp = 1.0f + mountainBoost * 3.5f;
    float coastFade = smoothstepf(1.5f, 8.0f, baseH);
    float detail = fbm3D(Vector3Scale(dir, 260.0f), 3, 2.0f, 0.45f) * amp * coastFade;

    float riverMask = smoothstepf(10.0f, 45.0f, flux) * smoothstepf(1.5f, 8.0f, baseH);
    float riverCarve = -riverMask * 3.0f;
    return detail + riverCarve;
}

PlanetHit Terrain::sampleAtDirection(Vector3 dir) const {
    Vector3 nDir = Vector3Normalize(dir);
    float baseH, lakeH, wetWeight, flux;
    sampleBaseInterpolated(nDir, baseH, lakeH, wetWeight, flux);

    float detail = evaluateMicroDetail(nDir, baseH, flux);
    float terrainH = baseH + detail;

    bool isLake = (wetWeight > 0.35f) && (lakeH > terrainH - 0.1f);
    bool isOcean = (baseH < SEA_LEVEL - 0.05f) || (terrainH < SEA_LEVEL - 0.05f && wetWeight > 0.15f);
    float effectiveWaterH = isLake ? lakeH : SEA_LEVEL;
    bool hasWater = isLake || isOcean;

    return PlanetHit{
        PLANET_RADIUS + terrainH,
        PLANET_RADIUS + effectiveWaterH,
        flux,
        hasWater
    };
}

SurfaceProps Terrain::sampleSurfaceProps(Vector3 dir) const {
    Vector3 nDir = Vector3Normalize(dir);
    PlanetHit hit = sampleAtDirection(nDir);

    Vector3 ref = (std::abs(nDir.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
    Vector3 east = Vector3Normalize(Vector3CrossProduct(ref, nDir));
    Vector3 north = Vector3Normalize(Vector3CrossProduct(nDir, east));
    Vector2D grad = calculateTangentGradient(nDir, east, north);
    float slope = std::sqrt(grad.x * grad.x + grad.y * grad.y);

    float hAboveSea = hit.terrainRadius - PLANET_RADIUS;
    float absLat = std::abs(nDir.y);
    float tempNoise = fbm3D(Vector3Scale(nDir, 5.2f), 2, 2.0f, 0.5f) * 0.14f;
    float temp = 1.0f - std::pow(absLat, 1.35f) * 0.96f - std::max(0.0f, hAboveSea) * 0.0040f + tempNoise;
    float humidity = clampf(fbm3D(Vector3Add(Vector3Scale(nDir, 4.4f), Vector3{ 29.1f, 7.3f, 14.2f }), 2, 2.0f, 0.5f) + 0.52f, 0.0f, 1.0f);
    float forestDensity = clampf(fbm3D(Vector3Add(Vector3Scale(nDir, 18.0f), Vector3{ 61.7f, 11.3f, 43.9f }), 2, 2.0f, 0.5f) + 0.50f, 0.0f, 1.0f);

    return SurfaceProps{
        hit.terrainRadius,
        hit.waterRadius,
        slope,
        hit.flux,
        temp,
        humidity,
        forestDensity,
        hit.hasWater
    };
}

void Terrain::gatherNearbyProps(Vector3 focusPos, PropInstanceLists& outProps) const {
    outProps.grass.clear();
    outProps.flowers.clear();
    outProps.bushes.clear();
    outProps.reeds.clear();
    outProps.rocks.clear();
    outProps.oakTrunks.clear();
    outProps.oakCanopies.clear();
    outProps.pineTrunks.clear();
    outProps.pineCanopies.clear();

    if (Vector3Length(focusPos) < 1.0f) return;
    Vector3 centerDir = Vector3Normalize(focusPos);

    int centerFace;
    float centerU, centerV;
    dirToFaceUv(centerDir, centerFace, centerU, centerV);

    // Helper para construir matriz tangente en la esfera
    auto makeSurfaceMatrix = [](Vector3 pos, Vector3 upDir, float yaw, float scaleXZ, float scaleY) -> Matrix {
        Vector3 ref = (std::abs(upDir.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
        Vector3 baseEast = Vector3Normalize(Vector3CrossProduct(ref, upDir));
        Vector3 baseNorth = Vector3Normalize(Vector3CrossProduct(upDir, baseEast));
        float cy = std::cos(yaw), sy = std::sin(yaw);
        Vector3 right = Vector3Add(Vector3Scale(baseEast, cy), Vector3Scale(baseNorth, sy));
        Vector3 fwd = Vector3Subtract(Vector3Scale(baseNorth, cy), Vector3Scale(baseEast, sy));
        return Matrix{
            right.x * scaleXZ, upDir.x * scaleY, fwd.x * scaleXZ, pos.x,
            right.y * scaleXZ, upDir.y * scaleY, fwd.y * scaleXZ, pos.y,
            right.z * scaleXZ, upDir.z * scaleY, fwd.z * scaleXZ, pos.z,
            0.0f,              0.0f,             0.0f,            1.0f
        };
    };

    auto cellRng = [&](int f, int ix, int iy, unsigned int salt) -> unsigned int {
        unsigned int h = seed ^ salt;
        h ^= static_cast<unsigned int>(f) * 73856093u;
        h ^= static_cast<unsigned int>(ix) * 19349663u;
        h ^= static_cast<unsigned int>(iy) * 83492791u;
        h ^= h >> 16; h *= 0x7feb352du;
        h ^= h >> 15; h *= 0x846ca68bu;
        h ^= h >> 16;
        return h;
    };
    auto nextFloat = [](unsigned int& state) -> float {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / 16777216.0f;
    };

    // Helper rápido de pendiente (diferencia finita de 2 muestras reutilizando h0) y clima bajo demanda
    auto fastSlope = [&](Vector3 d, float r0) -> float {
        Vector3 ref = (std::abs(d.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
        Vector3 east = Vector3Normalize(Vector3CrossProduct(ref, d));
        Vector3 north = Vector3Normalize(Vector3CrossProduct(d, east));
        const float epsMeters = 2.0f;
        const float dAngle = epsMeters / PLANET_RADIUS;
        float hE = sampleAtDirection(Vector3Add(d, Vector3Scale(east, dAngle))).terrainRadius;
        float hN = sampleAtDirection(Vector3Add(d, Vector3Scale(north, dAngle))).terrainRadius;
        float gx = (hE - r0) / epsMeters;
        float gy = (hN - r0) / epsMeters;
        return std::sqrt(gx * gx + gy * gy);
    };
    auto evalTemp = [&](Vector3 d, float hAboveSea) -> float {
        float absLat = std::abs(d.y);
        float tempNoise = fbm3D(Vector3Scale(d, 5.2f), 2, 2.0f, 0.5f) * 0.14f;
        return 1.0f - std::pow(absLat, 1.35f) * 0.96f - std::max(0.0f, hAboveSea) * 0.0040f + tempNoise;
    };
    auto evalHumidity = [&](Vector3 d) -> float {
        return clampf(fbm3D(Vector3Add(Vector3Scale(d, 4.4f), Vector3{ 29.1f, 7.3f, 14.2f }), 2, 2.0f, 0.5f) + 0.52f, 0.0f, 1.0f);
    };
    auto evalForestDensity = [&](Vector3 d) -> float {
        return clampf(fbm3D(Vector3Add(Vector3Scale(d, 18.0f), Vector3{ 61.7f, 11.3f, 43.9f }), 2, 2.0f, 0.5f) + 0.50f, 0.0f, 1.0f);
    };

    // 1. REGLAS DE HIERBA DENSA, FLORES Y JUNCOS (Rejilla ~13 m/celda, radio 56 m alrededor del jugador)
    constexpr int GRASS_GRID = 1200;
    constexpr float GRASS_RADIUS = 56.0f;
    constexpr float GRASS_RADIUS_SQ = GRASS_RADIUS * GRASS_RADIUS;
    const int grassCellSpan = 5;
    const float grassUvMargin = (GRASS_RADIUS / (PLANET_RADIUS * PI_F * 0.25f)) + (2.0f / GRASS_GRID) * 2.0f;

    // Consultar la cara actual y vecinas solo si el radio toca el borde de la cara
    for (int f = 0; f < 6; ++f) {
        FaceBasis fb = getFaceBasis(f);
        float major = Vector3DotProduct(centerDir, fb.forward);
        if (major < 0.25f) continue;

        float rawU = std::atan2(Vector3DotProduct(centerDir, fb.right), major) * (4.0f / PI_F);
        float rawV = std::atan2(Vector3DotProduct(centerDir, fb.up), major) * (4.0f / PI_F);
        if (rawU < -1.0f - grassUvMargin || rawU > 1.0f + grassUvMargin ||
            rawV < -1.0f - grassUvMargin || rawV > 1.0f + grassUvMargin) {
            continue;
        }

        float fu = clampf(rawU, -1.0f, 1.0f);
        float fv = clampf(rawV, -1.0f, 1.0f);

        int cix = static_cast<int>((fu + 1.0f) * 0.5f * GRASS_GRID);
        int ciy = static_cast<int>((fv + 1.0f) * 0.5f * GRASS_GRID);

        for (int dy = -grassCellSpan; dy <= grassCellSpan; ++dy) {
            int iy = ciy + dy;
            if (iy < 0 || iy >= GRASS_GRID) continue;
            for (int dx = -grassCellSpan; dx <= grassCellSpan; ++dx) {
                int ix = cix + dx;
                if (ix < 0 || ix >= GRASS_GRID) continue;

                unsigned int rng = cellRng(f, ix, iy, 0x11223344u);
                for (int s = 0; s < 42; ++s) {
                    float u = -1.0f + (static_cast<float>(ix) + nextFloat(rng)) * (2.0f / GRASS_GRID);
                    float v = -1.0f + (static_cast<float>(iy) + nextFloat(rng)) * (2.0f / GRASS_GRID);
                    Vector3 d = faceUvToDir(f, u, v);
                    Vector3 delta = {
                        (d.x - centerDir.x) * PLANET_RADIUS,
                        (d.y - centerDir.y) * PLANET_RADIUS,
                        (d.z - centerDir.z) * PLANET_RADIUS
                    };
                    float distSq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                    if (distSq > GRASS_RADIUS_SQ) continue;

                    PlanetHit hit = sampleAtDirection(d);
                    float h = hit.terrainRadius - PLANET_RADIUS;
                    if (hit.hasWater || h < 0.8f || h > 175.0f) continue;

                    float temp = evalTemp(d, h);
                    if (temp < 0.21f) continue;

                    float humidity = evalHumidity(d);
                    if (humidity < 0.24f && temp > 0.70f) continue; // Desierto seco

                    float slope = fastSlope(d, hit.terrainRadius);
                    if (slope > 0.50f) continue;

                    float dist = std::sqrt(distSq);
                    float distFade = 1.0f - smoothstepf(GRASS_RADIUS * 0.58f, GRASS_RADIUS, dist);
                    float yaw = nextFloat(rng) * 2.0f * PI_F;
                    float scXZ = (0.85f + nextFloat(rng) * 0.70f) * distFade;
                    float scY  = (0.72f + nextFloat(rng) * 0.78f) * distFade;
                    if (scY < 0.10f) continue;

                    // Juncos altos en orillas húmedas y riberas de ríos
                    if (s < 5 && (h < 4.8f || hit.flux > 11.0f) && humidity > 0.30f && slope < 0.36f) {
                        Vector3 reedPos = Vector3Scale(d, hit.terrainRadius - 0.06f);
                        outProps.reeds.push_back(makeSurfaceMatrix(reedPos, d, yaw, scXZ * 0.95f, scY * 1.05f));
                        continue;
                    }

                    if (h < 2.2f) continue;

                    // Parches naturales frondosos (claros sutiles + zonas muy tupidas)
                    float patchNoise = fbm3D(Vector3Scale(d, 110.0f), 2, 2.0f, 0.5f) + 0.52f;
                    float densityProb = clampf(0.45f + patchNoise * 0.75f + (humidity - 0.35f) * 0.5f, 0.25f, 1.0f);
                    if (nextFloat(rng) > densityProb) continue;

                    Vector3 surfPos = Vector3Scale(d, hit.terrainRadius - 0.06f);
                    outProps.grass.push_back(makeSurfaceMatrix(surfPos, d, yaw, scXZ, scY));

                    // Flores silvestres en racimos en praderas húmedas
                    if (s < 8 && slope < 0.32f && humidity > 0.38f && nextFloat(rng) < 0.45f) {
                        outProps.flowers.push_back(makeSurfaceMatrix(surfPos, d, yaw + 1.1f, scXZ * 0.92f, scY * 0.95f));
                    }
                }
            }
        }
    }

    // 2. REGLAS DE ROCAS, ARBUSTOS Y ÁRBOLES (Rejilla ~42 m/celda, radio 440 m alrededor del jugador)
    constexpr int MACRO_PROP_GRID = 360;
    constexpr float MACRO_RADIUS = 440.0f;
    constexpr float MACRO_RADIUS_SQ = MACRO_RADIUS * MACRO_RADIUS;
    const int macroSpan = 12;
    const float macroUvMargin = (MACRO_RADIUS / (PLANET_RADIUS * PI_F * 0.25f)) + (2.0f / MACRO_PROP_GRID) * 2.0f;

    for (int f = 0; f < 6; ++f) {
        FaceBasis fb = getFaceBasis(f);
        float major = Vector3DotProduct(centerDir, fb.forward);
        if (major < 0.20f) continue;

        float rawU = std::atan2(Vector3DotProduct(centerDir, fb.right), major) * (4.0f / PI_F);
        float rawV = std::atan2(Vector3DotProduct(centerDir, fb.up), major) * (4.0f / PI_F);
        if (rawU < -1.0f - macroUvMargin || rawU > 1.0f + macroUvMargin ||
            rawV < -1.0f - macroUvMargin || rawV > 1.0f + macroUvMargin) {
            continue;
        }

        float fu = clampf(rawU, -1.0f, 1.0f);
        float fv = clampf(rawV, -1.0f, 1.0f);

        int cix = static_cast<int>((fu + 1.0f) * 0.5f * MACRO_PROP_GRID);
        int ciy = static_cast<int>((fv + 1.0f) * 0.5f * MACRO_PROP_GRID);

        for (int dy = -macroSpan; dy <= macroSpan; ++dy) {
            int iy = ciy + dy;
            if (iy < 0 || iy >= MACRO_PROP_GRID) continue;
            for (int dx = -macroSpan; dx <= macroSpan; ++dx) {
                int ix = cix + dx;
                if (ix < 0 || ix >= MACRO_PROP_GRID) continue;

                unsigned int rng = cellRng(f, ix, iy, 0xA5A55A5Au);

                // Candidato a Roca (hasta 2 por celda en laderas, 1 en llanura)
                for (int rIdx = 0; rIdx < 2; ++rIdx) {
                    float u = -1.0f + (static_cast<float>(ix) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    float v = -1.0f + (static_cast<float>(iy) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    Vector3 d = faceUvToDir(f, u, v);
                    Vector3 delta = {
                        (d.x - centerDir.x) * PLANET_RADIUS,
                        (d.y - centerDir.y) * PLANET_RADIUS,
                        (d.z - centerDir.z) * PLANET_RADIUS
                    };
                    if (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z > MACRO_RADIUS_SQ) {
                        nextFloat(rng); nextFloat(rng); continue;
                    }

                    PlanetHit hit = sampleAtDirection(d);
                    float h = hit.terrainRadius - PLANET_RADIUS;
                    float roll = nextFloat(rng);
                    float yaw = nextFloat(rng) * 2.0f * PI_F;
                    float sc = 0.7f + nextFloat(rng) * 2.1f;

                    if (hit.hasWater || h <= 0.6f) continue;

                    float slope = fastSlope(d, hit.terrainRadius);
                    float spawnChance = (slope > 0.25f) ? 0.65f : 0.14f;
                    if (slope < 0.85f && roll < spawnChance) {
                        Vector3 pos = Vector3Scale(d, hit.terrainRadius - sc * 0.25f);
                        outProps.rocks.push_back(makeSurfaceMatrix(pos, d, yaw, sc * 1.25f, sc * 0.80f));
                    }
                }

                // Candidatos a Arbustos / Matorrales frondosos (hasta 4 por celda dentro de radio 240 m)
                for (int bIdx = 0; bIdx < 4; ++bIdx) {
                    float u = -1.0f + (static_cast<float>(ix) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    float v = -1.0f + (static_cast<float>(iy) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    Vector3 d = faceUvToDir(f, u, v);
                    Vector3 delta = {
                        (d.x - centerDir.x) * PLANET_RADIUS,
                        (d.y - centerDir.y) * PLANET_RADIUS,
                        (d.z - centerDir.z) * PLANET_RADIUS
                    };
                    float distSq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
                    float yaw = nextFloat(rng) * 2.0f * PI_F;
                    float sc = 0.65f + nextFloat(rng) * 0.75f;
                    if (distSq > 240.0f * 240.0f) continue;

                    PlanetHit hit = sampleAtDirection(d);
                    float h = hit.terrainRadius - PLANET_RADIUS;
                    if (hit.hasWater || h < 2.6f || h > 155.0f) continue;

                    float temp = evalTemp(d, h);
                    if (temp < 0.23f) continue;

                    float humidity = evalHumidity(d);
                    if (humidity < 0.27f) continue;

                    float slope = fastSlope(d, hit.terrainRadius);
                    if (slope > 0.54f) continue;

                    float bushChance = clampf(0.28f + humidity * 0.48f, 0.15f, 0.82f);
                    if (nextFloat(rng) > bushChance) continue;

                    float distFade = 1.0f - smoothstepf(175.0f, 240.0f, std::sqrt(distSq));
                    Vector3 pos = Vector3Scale(d, hit.terrainRadius - 0.12f);
                    outProps.bushes.push_back(makeSurfaceMatrix(pos, d, yaw, sc * distFade, sc * distFade));
                }

                // Candidatos a Árboles (hasta 4 por celda dentro de arboledas)
                for (int tIdx = 0; tIdx < 4; ++tIdx) {
                    float u = -1.0f + (static_cast<float>(ix) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    float v = -1.0f + (static_cast<float>(iy) + nextFloat(rng)) * (2.0f / MACRO_PROP_GRID);
                    Vector3 d = faceUvToDir(f, u, v);
                    Vector3 delta = {
                        (d.x - centerDir.x) * PLANET_RADIUS,
                        (d.y - centerDir.y) * PLANET_RADIUS,
                        (d.z - centerDir.z) * PLANET_RADIUS
                    };
                    if (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z > MACRO_RADIUS_SQ) {
                        nextFloat(rng); nextFloat(rng); continue;
                    }

                    PlanetHit hit = sampleAtDirection(d);
                    float h = hit.terrainRadius - PLANET_RADIUS;
                    float yaw = nextFloat(rng) * 2.0f * PI_F;
                    float sc = 0.78f + nextFloat(rng) * 0.62f;

                    // Reglas de bosque: tierra seca, sobre playa, bajo límite arbóreo, pendiente < 0.44, agrupado en arboledas
                    if (hit.hasWater || h < 4.5f || h > 115.0f) continue;

                    float temp = evalTemp(d, h);
                    if (temp < 0.25f) continue;

                    float humidity = evalHumidity(d);
                    if (humidity < 0.30f) continue;

                    float forestDensity = evalForestDensity(d);
                    float groveThreshold = (hit.flux > 14.0f) ? 0.34f : 0.50f;
                    if (forestDensity < groveThreshold) continue;

                    float slope = fastSlope(d, hit.terrainRadius);
                    if (slope > 0.44f) continue;

                    Vector3 pos = Vector3Scale(d, hit.terrainRadius - 0.15f);
                    Matrix tMat = makeSurfaceMatrix(pos, d, yaw, sc, sc);

                    // Pinos en zonas frías o altas; árboles frondosos en valles templados/cálidos
                    if (temp < 0.52f || h > 55.0f) {
                        outProps.pineTrunks.push_back(tMat);
                        outProps.pineCanopies.push_back(tMat);
                    } else {
                        outProps.oakTrunks.push_back(tMat);
                        outProps.oakCanopies.push_back(tMat);
                    }
                }
            }
        }
    }
}

float Terrain::getRadiusAt(Vector3 worldPos) const {
    if (Vector3Length(worldPos) < 0.001f) return PLANET_RADIUS;
    return sampleAtDirection(worldPos).terrainRadius;
}

Vector2D Terrain::calculateTangentGradient(Vector3 worldPos, Vector3 eastDir, Vector3 northDir) const {
    float len = Vector3Length(worldPos);
    if (len < 0.001f) return Vector2D{ 0.0f, 0.0f };
    Vector3 dir = Vector3Scale(worldPos, 1.0f / len);

    const float epsMeters = 2.0f;
    float dAngle = epsMeters / PLANET_RADIUS;

    float hE1 = sampleAtDirection(Vector3Add(dir, Vector3Scale(eastDir, dAngle))).terrainRadius;
    float hE0 = sampleAtDirection(Vector3Subtract(dir, Vector3Scale(eastDir, dAngle))).terrainRadius;
    float hN1 = sampleAtDirection(Vector3Add(dir, Vector3Scale(northDir, dAngle))).terrainRadius;
    float hN0 = sampleAtDirection(Vector3Subtract(dir, Vector3Scale(northDir, dAngle))).terrainRadius;

    return Vector2D{
        (hE1 - hE0) / (2.0f * epsMeters),
        (hN1 - hN0) / (2.0f * epsMeters)
    };
}

float Terrain::getSlopeAt(Vector3 worldPos) const {
    Vector3 up = Vector3Normalize(worldPos);
    Vector3 ref = (std::abs(up.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
    Vector3 east = Vector3Normalize(Vector3CrossProduct(ref, up));
    Vector3 north = Vector3Normalize(Vector3CrossProduct(up, east));
    Vector2D g = calculateTangentGradient(worldPos, east, north);
    return std::sqrt(g.x * g.x + g.y * g.y);
}

Color Terrain::computeBiomeColor(Vector3 dir, float hAboveSea, float slope, float flux, bool hasWater, bool isLake) const {
    const Color colSeaBed    = {  88,  84,  72, 255 };
    const Color colShore     = { 212, 194, 148, 255 };
    const Color colTropGreen = {  48, 118,  46, 255 };
    const Color colSavanna   = { 158, 152,  82, 255 };
    const Color colDesert    = { 206, 178, 122, 255 };
    const Color colGrass     = {  68, 126,  58, 255 };
    const Color colSteppe    = { 114, 122,  76, 255 };
    const Color colTundra    = { 126, 122, 112, 255 };
    const Color colRock      = {  94,  88,  82, 255 };
    const Color colDarkRock  = {  60,  56,  54, 255 };
    const Color colSnow      = { 240, 245, 252, 255 };
    const Color colRiverBed  = {  52,  82,  96, 255 };

    // Clima realista: ecuador cálido, polos fríos y descenso térmico con la altitud
    float absLat = std::abs(dir.y);
    float tempNoise = fbm3D(Vector3Scale(dir, 5.2f), 2, 2.0f, 0.5f) * 0.14f;
    float temp = 1.0f - std::pow(absLat, 1.35f) * 0.96f - std::max(0.0f, hAboveSea) * 0.0040f + tempNoise;
    float humidity = clampf(fbm3D(Vector3Add(Vector3Scale(dir, 4.4f), Vector3{ 29.1f, 7.3f, 14.2f }), 2, 2.0f, 0.5f) + 0.52f, 0.0f, 1.0f);

    Color albedo = colGrass;
    if (hAboveSea < -2.5f) {
        albedo = colSeaBed;
    } else if (hAboveSea < 6.5f) {
        Color shore = lerpColor(colSeaBed, colShore, smoothstepf(-2.5f, 0.8f, hAboveSea));
        Color lowLand = (temp > 0.65f) ? lerpColor(colTropGreen, colSavanna, smoothstepf(0.45f, 0.25f, humidity)) : colGrass;
        lowLand = lerpColor(colTundra, lowLand, smoothstepf(0.22f, 0.42f, temp));
        albedo = lerpColor(shore, lowLand, smoothstepf(2.2f, 6.5f, hAboveSea));
    } else {
        Color warmBiome = lerpColor(colDesert, colSavanna, smoothstepf(0.25f, 0.50f, humidity));
        warmBiome = lerpColor(warmBiome, colTropGreen, smoothstepf(0.50f, 0.78f, humidity));

        Color tempBiome = lerpColor(colSteppe, colGrass, smoothstepf(0.30f, 0.65f, humidity));
        Color coldBiome = colTundra;

        albedo = lerpColor(coldBiome, tempBiome, smoothstepf(0.24f, 0.48f, temp));
        albedo = lerpColor(albedo, warmBiome, smoothstepf(0.62f, 0.86f, temp));
    }

    if ((hasWater || isLake) && hAboveSea > 2.0f && temp > 0.22f) {
        albedo = lerpColor(albedo, colShore, 0.45f);
    }
    float riverWet = smoothstepf(12.0f, 50.0f, flux) * smoothstepf(0.0f, 6.0f, hAboveSea);
    albedo = lerpColor(albedo, colRiverBed, riverWet * 0.65f);

    float rockMask = smoothstepf(0.36f, 0.82f, slope);
    Color rockTone = lerpColor(colRock, colDarkRock, smoothstepf(0.68f, 1.30f, slope));
    albedo = lerpColor(albedo, rockTone, rockMask);

    // Nieve permanente en polos incluso en costa, y en cumbres muy altas del ecuador
    float snowMask = smoothstepf(0.23f, 0.12f, temp) * smoothstepf(-1.0f, 3.0f, hAboveSea);
    float snowSlope = 1.0f - smoothstepf(0.52f, 0.92f, slope);
    albedo = lerpColor(albedo, colSnow, snowMask * snowSlope);

    return albedo;
}

Color Terrain::computeVertexClimate(Vector3 dir, float hAboveSea, float slope, float flux) const {
    float absLat = std::abs(dir.y);
    float tempNoise = fbm3D(Vector3Scale(dir, 5.2f), 2, 2.0f, 0.5f) * 0.14f;
    float temp = clampf(1.0f - std::pow(absLat, 1.35f) * 0.96f - std::max(0.0f, hAboveSea) * 0.0040f + tempNoise, 0.0f, 1.0f);
    float humidity = clampf(fbm3D(Vector3Add(Vector3Scale(dir, 4.4f), Vector3{ 29.1f, 7.3f, 14.2f }), 2, 2.0f, 0.5f) + 0.52f, 0.0f, 1.0f);
    float riverWet = clampf(smoothstepf(12.0f, 50.0f, flux) * smoothstepf(0.0f, 6.0f, hAboveSea), 0.0f, 1.0f);
    float cavityAO = clampf(1.0f - riverWet * 0.22f - smoothstepf(0.55f, 1.45f, slope) * 0.18f, 0.55f, 1.0f);

    return Color{
        static_cast<unsigned char>(temp * 255.0f + 0.5f),
        static_cast<unsigned char>(humidity * 255.0f + 0.5f),
        static_cast<unsigned char>(riverWet * 255.0f + 0.5f),
        static_cast<unsigned char>(cavityAO * 255.0f + 0.5f)
    };
}

Image Terrain::generateWorldMapImage(int width, int height) const {
    Image img = GenImageColor(width, height, BLACK);
    Color* pixels = static_cast<Color*>(img.data);

    const Color colDeepOcean = {  18,  56, 108, 255 };
    const Color colShallow   = {  42, 128, 168, 255 };
    const Color colLake      = {  54, 148, 195, 255 };
    const Color colPolarIce  = { 215, 232, 245, 255 };
    const Color colRiver     = {  64, 158, 212, 255 };

    for (int py = 0; py < height; ++py) {
        float lat = (0.5f - (static_cast<float>(py) + 0.5f) / static_cast<float>(height)) * PI_F;
        float cosLat = std::cos(lat);
        float sinLat = std::sin(lat);

        for (int px = 0; px < width; ++px) {
            float lon = ((static_cast<float>(px) + 0.5f) / static_cast<float>(width) - 0.5f) * (2.0f * PI_F);
            Vector3 dir = { cosLat * std::cos(lon), sinLat, cosLat * std::sin(lon) };

            float baseH, lakeH, wetWeight, flux;
            sampleBaseInterpolated(dir, baseH, lakeH, wetWeight, flux);

            Vector3 dirE = Vector3Normalize(Vector3{ cosLat * std::cos(lon + 0.02f), sinLat, cosLat * std::sin(lon + 0.02f) });
            Vector3 dirN = Vector3Normalize(Vector3{ std::cos(lat + 0.02f) * std::cos(lon), std::sin(lat + 0.02f), std::cos(lat + 0.02f) * std::sin(lon) });
            float hE, hN, dummy1, dummy2, dummy3;
            sampleBaseInterpolated(dirE, hE, dummy1, dummy2, dummy3);
            sampleBaseInterpolated(dirN, hN, dummy1, dummy2, dummy3);

            float approxSlope = std::sqrt((baseH - hE) * (baseH - hE) + (baseH - hN) * (baseH - hN)) * 0.008f;
            float shade = clampf(1.0f + ((baseH - hE) + (baseH - hN)) * 0.025f, 0.65f, 1.25f);

            Color c;
            bool isLake = (wetWeight > 0.35f) && (lakeH > baseH + 0.2f) && (lakeH > SEA_LEVEL + 0.5f);
            bool isOcean = (baseH < SEA_LEVEL);

            if (isOcean) {
                float depthT = smoothstepf(-45.0f, 0.0f, baseH);
                c = lerpColor(colDeepOcean, colShallow, depthT);
                float polarSeaIce = smoothstepf(0.90f, 0.96f, std::abs(dir.y));
                c = lerpColor(c, colPolarIce, polarSeaIce * 0.65f);
            } else if (isLake) {
                c = colLake;
            } else {
                c = computeBiomeColor(dir, baseH, approxSlope, flux, false, false);
                if (flux > 18.0f) {
                    c = lerpColor(c, colRiver, smoothstepf(18.0f, 55.0f, flux) * 0.85f);
                }
                c.r = static_cast<unsigned char>(clampf(c.r * shade, 0.0f, 255.0f));
                c.g = static_cast<unsigned char>(clampf(c.g * shade, 0.0f, 255.0f));
                c.b = static_cast<unsigned char>(clampf(c.b * shade, 0.0f, 255.0f));
            }

            pixels[py * width + px] = c;
        }
    }

    return img;
}

std::unique_ptr<Terrain::QuadNode> Terrain::createNode(int face, int depth, int ix, int iy, float uMin, float uMax, float vMin, float vMax) {
    auto node = std::make_unique<QuadNode>();
    node->face = face;
    node->depth = depth;
    node->ix = ix;
    node->iy = iy;
    node->uMin = uMin;
    node->uMax = uMax;
    node->vMin = vMin;
    node->vMax = vMax;

    float uMid = 0.5f * (uMin + uMax);
    float vMid = 0.5f * (vMin + vMax);
    Vector3 dirCenter = faceUvToDir(face, uMid, vMid);
    node->centerWorld = Vector3Scale(dirCenter, PLANET_RADIUS);

    Vector3 dirCorner = faceUvToDir(face, uMin, vMin);
    float cornerDist = Vector3Distance(node->centerWorld, Vector3Scale(dirCorner, PLANET_RADIUS));
    node->boundingRadius = cornerDist + 520.0f;
    node->isLeaf = true;
    return node;
}

void Terrain::buildNodeMeshes(QuadNode& node) {
    node.unloadMeshes();

    constexpr int VERTS = CHUNK_QUADS + 1;
    constexpr int SURFACE_VERTS = VERTS * VERTS;
    constexpr int SKIRT_VERTS = VERTS * 4;
    constexpr int TOTAL_VERTS = SURFACE_VERTS + SKIRT_VERTS;

    constexpr int SURFACE_TRIS = CHUNK_QUADS * CHUNK_QUADS * 2;
    constexpr int SKIRT_TRIS = CHUNK_QUADS * 4 * 2;
    constexpr int TOTAL_TRIS = SURFACE_TRIS + SKIRT_TRIS;

    const float stepU = (node.uMax - node.uMin) / static_cast<float>(CHUNK_QUADS);
    const float stepV = (node.vMax - node.vMin) / static_cast<float>(CHUNK_QUADS);
    const float arcStepMeters = (stepU * (PI_F * 0.25f)) * PLANET_RADIUS;
    const float skirtDepth = std::max(2.5f, arcStepMeters * 0.22f);

    constexpr int PADDED = VERTS + 2;
    std::vector<PlanetHit> samples(PADDED * PADDED);
    std::vector<Vector3> dirs(PADDED * PADDED);

    for (int y = 0; y < PADDED; ++y) {
        float v = node.vMin + static_cast<float>(y - 1) * stepV;
        for (int x = 0; x < PADDED; ++x) {
            float u = node.uMin + static_cast<float>(x - 1) * stepU;
            Vector3 d = faceUvToDir(node.face, u, v);
            dirs[y * PADDED + x] = d;
            samples[y * PADDED + x] = sampleAtDirection(d);
        }
    }

    auto getP = [&](int sx, int sy) -> Vector3 {
        int idx = (sy + 1) * PADDED + (sx + 1);
        return Vector3Scale(dirs[idx], samples[idx].terrainRadius);
    };
    auto getS = [&](int sx, int sy) -> const PlanetHit& {
        return samples[(sy + 1) * PADDED + (sx + 1)];
    };

    Mesh mesh = { 0 };
    mesh.vertexCount = TOTAL_VERTS;
    mesh.triangleCount = TOTAL_TRIS;
    mesh.vertices = static_cast<float*>(MemAlloc(TOTAL_VERTS * 3 * sizeof(float)));
    mesh.normals  = static_cast<float*>(MemAlloc(TOTAL_VERTS * 3 * sizeof(float)));
    mesh.colors   = static_cast<unsigned char*>(MemAlloc(TOTAL_VERTS * 4 * sizeof(unsigned char)));
    mesh.indices  = static_cast<unsigned short*>(MemAlloc(TOTAL_TRIS * 3 * sizeof(unsigned short)));

    bool chunkNeedsWater = false;
    Vector3 centroid = { 0.0f, 0.0f, 0.0f };

    for (int y = 0; y < VERTS; ++y) {
        for (int x = 0; x < VERTS; ++x) {
            int idx = y * VERTS + x;
            Vector3 pos = getP(x, y);
            centroid.x += pos.x;
            centroid.y += pos.y;
            centroid.z += pos.z;
            const PlanetHit& hit = getS(x, y);
            Vector3 radialUp = dirs[(y + 1) * PADDED + (x + 1)];

            if (hit.hasWater) chunkNeedsWater = true;

            Vector3 pR = getP(x + 1, y);
            Vector3 pL = getP(x - 1, y);
            Vector3 pU = getP(x, y + 1);
            Vector3 pD = getP(x, y - 1);

            Vector3 tangX = Vector3Subtract(pR, pL);
            Vector3 tangY = Vector3Subtract(pU, pD);
            Vector3 n = Vector3Normalize(Vector3CrossProduct(tangX, tangY));
            if (Vector3DotProduct(n, radialUp) < 0.0f) n = Vector3Negate(n);

            float cosSlope = clampf(Vector3DotProduct(n, radialUp), 0.0f, 1.0f);
            float slope = std::sqrt(std::max(0.0f, 1.0f - cosSlope * cosSlope)) / std::max(cosSlope, 0.1f);
            float hAboveSea = hit.terrainRadius - PLANET_RADIUS;

            mesh.vertices[idx * 3 + 0] = pos.x;
            mesh.vertices[idx * 3 + 1] = pos.y;
            mesh.vertices[idx * 3 + 2] = pos.z;

            mesh.normals[idx * 3 + 0] = n.x;
            mesh.normals[idx * 3 + 1] = n.y;
            mesh.normals[idx * 3 + 2] = n.z;

            Color climate = computeVertexClimate(radialUp, hAboveSea, slope, hit.flux);

            mesh.colors[idx * 4 + 0] = climate.r;
            mesh.colors[idx * 4 + 1] = climate.g;
            mesh.colors[idx * 4 + 2] = climate.b;
            mesh.colors[idx * 4 + 3] = climate.a;
        }
    }

    int iIdx = 0;
    for (int y = 0; y < CHUNK_QUADS; ++y) {
        for (int x = 0; x < CHUNK_QUADS; ++x) {
            unsigned short a = static_cast<unsigned short>(y * VERTS + x);
            unsigned short b = static_cast<unsigned short>(y * VERTS + (x + 1));
            unsigned short c = static_cast<unsigned short>((y + 1) * VERTS + x);
            unsigned short d = static_cast<unsigned short>((y + 1) * VERTS + (x + 1));

            mesh.indices[iIdx++] = a; mesh.indices[iIdx++] = b; mesh.indices[iIdx++] = c;
            mesh.indices[iIdx++] = b; mesh.indices[iIdx++] = d; mesh.indices[iIdx++] = c;
        }
    }

    auto addSkirtEdge = [&](int startVertBase, auto getEdgeIdx, bool flipWinding) {
        for (int k = 0; k < VERTS; ++k) {
            int surfIdx = getEdgeIdx(k);
            int svIdx = startVertBase + k;
            Vector3 radialUp = Vector3Normalize(Vector3{
                mesh.vertices[surfIdx * 3 + 0],
                mesh.vertices[surfIdx * 3 + 1],
                mesh.vertices[surfIdx * 3 + 2]
            });

            mesh.vertices[svIdx * 3 + 0] = mesh.vertices[surfIdx * 3 + 0] - radialUp.x * skirtDepth;
            mesh.vertices[svIdx * 3 + 1] = mesh.vertices[surfIdx * 3 + 1] - radialUp.y * skirtDepth;
            mesh.vertices[svIdx * 3 + 2] = mesh.vertices[surfIdx * 3 + 2] - radialUp.z * skirtDepth;

            mesh.normals[svIdx * 3 + 0] = mesh.normals[surfIdx * 3 + 0];
            mesh.normals[svIdx * 3 + 1] = mesh.normals[surfIdx * 3 + 1];
            mesh.normals[svIdx * 3 + 2] = mesh.normals[surfIdx * 3 + 2];

            mesh.colors[svIdx * 4 + 0] = mesh.colors[surfIdx * 4 + 0];
            mesh.colors[svIdx * 4 + 1] = mesh.colors[surfIdx * 4 + 1];
            mesh.colors[svIdx * 4 + 2] = mesh.colors[surfIdx * 4 + 2];
            mesh.colors[svIdx * 4 + 3] = 255;
        }

        for (int k = 0; k < CHUNK_QUADS; ++k) {
            unsigned short a = static_cast<unsigned short>(getEdgeIdx(k));
            unsigned short b = static_cast<unsigned short>(getEdgeIdx(k + 1));
            unsigned short sa = static_cast<unsigned short>(startVertBase + k);
            unsigned short sb = static_cast<unsigned short>(startVertBase + k + 1);
            if (!flipWinding) {
                mesh.indices[iIdx++] = a;  mesh.indices[iIdx++] = sa; mesh.indices[iIdx++] = b;
                mesh.indices[iIdx++] = b;  mesh.indices[iIdx++] = sa; mesh.indices[iIdx++] = sb;
            } else {
                mesh.indices[iIdx++] = a;  mesh.indices[iIdx++] = b;  mesh.indices[iIdx++] = sa;
                mesh.indices[iIdx++] = b;  mesh.indices[iIdx++] = sb; mesh.indices[iIdx++] = sa;
            }
        }
    };

    addSkirtEdge(SURFACE_VERTS + VERTS * 0, [&](int k) { return k; }, false);
    addSkirtEdge(SURFACE_VERTS + VERTS * 1, [&](int k) { return (VERTS - 1) * VERTS + k; }, true);
    addSkirtEdge(SURFACE_VERTS + VERTS * 2, [&](int k) { return k * VERTS; }, true);
    addSkirtEdge(SURFACE_VERTS + VERTS * 3, [&](int k) { return k * VERTS + (VERTS - 1); }, false);

    UploadMesh(&mesh, false);
    node.terrainMesh = mesh;
    node.hasTerrainMesh = true;

    // Ajustar esfera envolvente exacta al relieve real (y nivel de agua) del chunk
    node.centerWorld = Vector3Scale(centroid, 1.0f / static_cast<float>(SURFACE_VERTS));
    float maxR2 = 0.0f;
    for (int y = 0; y < VERTS; ++y) {
        for (int x = 0; x < VERTS; ++x) {
            int i = y * VERTS + x;
            const PlanetHit& hit = getS(x, y);
            Vector3 d = dirs[(y + 1) * PADDED + (x + 1)];
            float maxH = hit.hasWater ? std::max(hit.terrainRadius, hit.waterRadius) : hit.terrainRadius;
            Vector3 pMax = Vector3Scale(d, maxH);
            float dx = pMax.x - node.centerWorld.x;
            float dy = pMax.y - node.centerWorld.y;
            float dz = pMax.z - node.centerWorld.z;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > maxR2) maxR2 = d2;
        }
    }
    node.boundingRadius = std::sqrt(maxR2) + 4.0f;

    if (chunkNeedsWater) {
        std::vector<unsigned short> waterIndices;
        waterIndices.reserve(SURFACE_TRIS * 3);

        for (int y = 0; y < CHUNK_QUADS; ++y) {
            for (int x = 0; x < CHUNK_QUADS; ++x) {
                const PlanetHit& sA = getS(x, y);
                const PlanetHit& sB = getS(x + 1, y);
                const PlanetHit& sC = getS(x, y + 1);
                const PlanetHit& sD = getS(x + 1, y + 1);

                if (sA.hasWater || sB.hasWater || sC.hasWater || sD.hasWater) {
                    unsigned short a = static_cast<unsigned short>(y * VERTS + x);
                    unsigned short b = static_cast<unsigned short>(y * VERTS + (x + 1));
                    unsigned short c = static_cast<unsigned short>((y + 1) * VERTS + x);
                    unsigned short d = static_cast<unsigned short>((y + 1) * VERTS + (x + 1));
                    waterIndices.push_back(a); waterIndices.push_back(b); waterIndices.push_back(c);
                    waterIndices.push_back(b); waterIndices.push_back(d); waterIndices.push_back(c);
                }
            }
        }

        if (!waterIndices.empty()) {
            Mesh wMesh = { 0 };
            wMesh.vertexCount = SURFACE_VERTS;
            wMesh.triangleCount = static_cast<int>(waterIndices.size() / 3);
            wMesh.vertices = static_cast<float*>(MemAlloc(SURFACE_VERTS * 3 * sizeof(float)));
            wMesh.normals  = static_cast<float*>(MemAlloc(SURFACE_VERTS * 3 * sizeof(float)));
            wMesh.indices  = static_cast<unsigned short*>(MemAlloc(static_cast<unsigned int>(waterIndices.size() * sizeof(unsigned short))));

            for (int y = 0; y < VERTS; ++y) {
                for (int x = 0; x < VERTS; ++x) {
                    int idx = y * VERTS + x;
                    const PlanetHit& hit = getS(x, y);
                    Vector3 d = dirs[(y + 1) * PADDED + (x + 1)];
                    float wr = hit.hasWater ? hit.waterRadius : std::min(hit.waterRadius, hit.terrainRadius - 2.0f);
                    Vector3 wp = Vector3Scale(d, wr);

                    wMesh.vertices[idx * 3 + 0] = wp.x;
                    wMesh.vertices[idx * 3 + 1] = wp.y;
                    wMesh.vertices[idx * 3 + 2] = wp.z;

                    wMesh.normals[idx * 3 + 0] = d.x;
                    wMesh.normals[idx * 3 + 1] = d.y;
                    wMesh.normals[idx * 3 + 2] = d.z;
                }
            }

            for (size_t i = 0; i < waterIndices.size(); ++i) {
                wMesh.indices[i] = waterIndices[i];
            }

            UploadMesh(&wMesh, false);
            node.waterMesh = wMesh;
            node.hasWaterMesh = true;
        }
    }
}

void Terrain::updateNodeRecursive(QuadNode& node, Vector3 cameraPos, int& budget) {
    float distToCenter = Vector3Distance(cameraPos, node.centerWorld);
    float nodeArcSize = (node.uMax - node.uMin) * (PI_F * 0.25f) * PLANET_RADIUS;
    bool shouldSplit = (node.depth < MAX_LOD_DEPTH) && (distToCenter < nodeArcSize * lodFactor + node.boundingRadius * 0.55f);

    if (shouldSplit) {
        if (node.isLeaf) {
            float uMid = 0.5f * (node.uMin + node.uMax);
            float vMid = 0.5f * (node.vMin + node.vMax);
            int nd = node.depth + 1;

            node.children[0] = createNode(node.face, nd, node.ix * 2,     node.iy * 2,     node.uMin, uMid, node.vMin, vMid);
            node.children[1] = createNode(node.face, nd, node.ix * 2 + 1, node.iy * 2,     uMid, node.uMax, node.vMin, vMid);
            node.children[2] = createNode(node.face, nd, node.ix * 2,     node.iy * 2 + 1, node.uMin, uMid, vMid, node.vMax);
            node.children[3] = createNode(node.face, nd, node.ix * 2 + 1, node.iy * 2 + 1, uMid, node.uMax, vMid, node.vMax);

            node.unloadMeshes();
            node.isLeaf = false;
        }

        for (int i = 0; i < 4; ++i) {
            updateNodeRecursive(*node.children[i], cameraPos, budget);
        }
    } else {
        if (!node.isLeaf) {
            for (int i = 0; i < 4; ++i) {
                node.children[i].reset();
            }
            node.isLeaf = true;
        }

        if (!node.hasTerrainMesh && budget > 0) {
            buildNodeMeshes(node);
            budget--;
        }
    }
}

void Terrain::update(Vector3 cameraPosition) {
    bool firstBuild = true;
    for (int f = 0; f < 6; ++f) {
        if (roots[f]->hasTerrainMesh || !roots[f]->isLeaf) {
            firstBuild = false;
            break;
        }
    }
    int budget = firstBuild ? 640 : 24;

    for (int f = 0; f < 6; ++f) {
        updateNodeRecursive(*roots[f], cameraPosition, budget);
    }
}

CameraFrustum Terrain::buildFrustum(const Camera3D& cam, float aspect, float farDist) {
    Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
    Vector3 upIn = Vector3Normalize(cam.up);
    Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, upIn));
    Vector3 trueUp = Vector3CrossProduct(right, fwd);

    float halfV = std::tan(cam.fovy * 0.5f * (PI_F / 180.0f));
    float halfH = halfV * aspect;

    // Margen sutil (1.03x) para absorber redondeos de cámara / MSAA en bordes
    halfV *= 1.03f;
    halfH *= 1.03f;

    float invH = 1.0f / std::sqrt(1.0f + halfH * halfH);
    float invV = 1.0f / std::sqrt(1.0f + halfV * halfV);

    float occR = PLANET_RADIUS - 80.0f;
    float camDist = Vector3Length(cam.position);
    float camHorizon = (camDist > occR) ? std::sqrt(camDist * camDist - occR * occR) : 0.0f;

    return CameraFrustum{
        cam.position,
        fwd,
        right,
        trueUp,
        invH,
        halfH * invH,
        invV,
        halfV * invV,
        farDist,
        camHorizon,
        occR
    };
}

bool Terrain::isNodeVisible(const QuadNode& node, const CameraFrustum* frustum) const {
    if (!frustum) return true;

    Vector3 v = Vector3Subtract(node.centerWorld, frustum->camPos);
    float r = node.boundingRadius;

    float z = Vector3DotProduct(v, frustum->forward);
    if (z < -r || z > frustum->farDist + r) return false;

    float x = std::abs(Vector3DotProduct(v, frustum->right));
    if (x * frustum->nx - z * frustum->nzH > r) return false;

    float y = std::abs(Vector3DotProduct(v, frustum->up));
    if (y * frustum->ny - z * frustum->nzV > r) return false;

    // Culling analítico por horizonte esférico del planeta
    if (frustum->camHorizonDist > 0.0f) {
        float cLen = Vector3Length(node.centerWorld) + r;
        float occR = frustum->occluderRadius;
        float nodeHorizon = (cLen > occR) ? std::sqrt(cLen * cLen - occR * occR) : 0.0f;
        float distSq = Vector3DotProduct(v, v);
        float maxVis = frustum->camHorizonDist + nodeHorizon + r;
        if (distSq > maxVis * maxVis) return false;
    }

    return true;
}

void Terrain::collectVisibleNodes(const QuadNode& node, bool drawWaterPass, const CameraFrustum* frustum, std::vector<const QuadNode*>& outNodes) const {
    if (!isNodeVisible(node, frustum)) {
        if (!drawWaterPass && node.isLeaf && node.hasTerrainMesh) {
            lastCulledChunks++;
        }
        return;
    }

    if (node.isLeaf) {
        if (!drawWaterPass) {
            if (node.hasTerrainMesh) outNodes.push_back(&node);
        } else {
            if (node.hasWaterMesh) outNodes.push_back(&node);
        }
        return;
    }

    for (int i = 0; i < 4; ++i) {
        if (node.children[i]) collectVisibleNodes(*node.children[i], drawWaterPass, frustum, outNodes);
    }
}

void Terrain::drawNodeRecursive(const QuadNode& node, Material terrainMat, Material waterMat, bool drawWaterPass, const CameraFrustum* frustum) const {
    if (!isNodeVisible(node, frustum)) {
        if (!drawWaterPass && node.isLeaf && node.hasTerrainMesh) {
            lastCulledChunks++;
        }
        return;
    }

    if (node.isLeaf) {
        if (!drawWaterPass) {
            if (node.hasTerrainMesh) {
                DrawMesh(node.terrainMesh, terrainMat, MatrixIdentity());
                lastDrawnChunks++;
            }
        } else {
            if (node.hasWaterMesh) DrawMesh(node.waterMesh, waterMat, MatrixIdentity());
        }
        return;
    }

    for (int i = 0; i < 4; ++i) {
        if (node.children[i]) drawNodeRecursive(*node.children[i], terrainMat, waterMat, drawWaterPass, frustum);
    }
}

void Terrain::drawTerrain(Material terrainMaterial) const {
    lastDrawnChunks = 0;
    lastCulledChunks = 0;
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) drawNodeRecursive(*roots[f], terrainMaterial, terrainMaterial, false, nullptr);
    }
}

void Terrain::drawTerrain(Material terrainMaterial, const CameraFrustum& frustum) const {
    lastDrawnChunks = 0;
    lastCulledChunks = 0;
    std::vector<const QuadNode*> visible;
    visible.reserve(320);
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) collectVisibleNodes(*roots[f], false, &frustum, visible);
    }

    // Ordenar Front-to-Back para maximizar rechazo Early-Z en GPU antes del shader triplanar
    Vector3 camPos = frustum.camPos;
    std::sort(visible.begin(), visible.end(), [camPos](const QuadNode* a, const QuadNode* b) {
        return Vector3DistanceSqr(camPos, a->centerWorld) < Vector3DistanceSqr(camPos, b->centerWorld);
    });

    for (const QuadNode* n : visible) {
        DrawMesh(n->terrainMesh, terrainMaterial, MatrixIdentity());
        lastDrawnChunks++;
    }
}

void Terrain::drawWater(Material waterMaterial) const {
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) drawNodeRecursive(*roots[f], waterMaterial, waterMaterial, true, nullptr);
    }
}

void Terrain::drawWater(Material waterMaterial, const CameraFrustum& frustum) const {
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) drawNodeRecursive(*roots[f], waterMaterial, waterMaterial, true, &frustum);
    }
}

void Terrain::countStatsRecursive(const QuadNode& node, int& outChunks, int& outWaterChunks) const {
    if (node.isLeaf) {
        if (node.hasTerrainMesh) outChunks++;
        if (node.hasWaterMesh) outWaterChunks++;
        return;
    }
    for (int i = 0; i < 4; ++i) {
        if (node.children[i]) countStatsRecursive(*node.children[i], outChunks, outWaterChunks);
    }
}

int Terrain::getLoadedChunksCount() const {
    int c = 0, w = 0;
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) countStatsRecursive(*roots[f], c, w);
    }
    return c;
}

float Terrain::getEstimatedVRAMUsageMB() const {
    int c = 0, w = 0;
    for (int f = 0; f < 6; ++f) {
        if (roots[f]) countStatsRecursive(*roots[f], c, w);
    }
    constexpr unsigned long long surfVerts = (CHUNK_QUADS + 1) * (CHUNK_QUADS + 1);
    constexpr unsigned long long totalVerts = surfVerts + (CHUNK_QUADS + 1) * 4;
    constexpr unsigned long long totalTris = CHUNK_QUADS * CHUNK_QUADS * 2 + CHUNK_QUADS * 4 * 2;
    constexpr unsigned long long tBytes =
        totalVerts * (3 * sizeof(float) + 3 * sizeof(float) + 4 * sizeof(unsigned char)) +
        (totalTris * 3) * sizeof(unsigned short);
    constexpr unsigned long long wBytes =
        surfVerts * (3 * sizeof(float) + 3 * sizeof(float)) +
        (CHUNK_QUADS * CHUNK_QUADS * 6) * sizeof(unsigned short);
    return static_cast<float>(c * tBytes + w * wBytes) / (1024.0f * 1024.0f);
}

float Terrain::getBaseRAMUsageMB() const {
    unsigned long long total =
        baseTerrainH.capacity() * sizeof(float) +
        baseLakeH.capacity() * sizeof(float) +
        baseWet.capacity() * sizeof(unsigned char) +
        baseFlux.capacity() * sizeof(float);
    return static_cast<float>(total) / (1024.0f * 1024.0f);
}

void Terrain::setConfig(unsigned int s, float sc) {
    seed = s;
    scale = sc;
    initPermutationTable();
    generateGeologicalBase();

    for (int f = 0; f < 6; ++f) {
        roots[f] = createNode(f, 0, 0, 0, -1.0f, 1.0f, -1.0f, 1.0f);
    }
}

Vector3 Terrain::findScenicSpawnDirection() const {
    // Buscar una costa/valle soleado en zona templada o tropical (evitar polos extremos al nacer)
    Vector3 bestDir = Vector3Normalize(Vector3{ 0.75f, 0.22f, 0.62f });
    float bestScore = -1e9f;

    for (int f = 0; f < 6; ++f) {
        for (int y = 12; y < BASE_RES; y += 12) {
            float v = -1.0f + (static_cast<float>(y) + 0.5f) * (2.0f / BASE_RES);
            for (int x = 12; x < BASE_RES; x += 12) {
                float u = -1.0f + (static_cast<float>(x) + 0.5f) * (2.0f / BASE_RES);
                Vector3 d = faceUvToDir(f, u, v);
                float h = baseTerrainH[baseIndex(f, x, y)];
                if (baseWet[baseIndex(f, x, y)]) continue;
                float latPenalty = std::abs(d.y) * 40.0f;
                float sunBonus = std::max(0.0f, Vector3DotProduct(d, Vector3Normalize(Vector3{ 0.65f, 0.35f, 0.55f })));
                float elevScore = (h >= 2.0f && h <= 22.0f) ? 45.0f : -std::abs(h - 12.0f);
                float score = elevScore + sunBonus * 30.0f - latPenalty;
                if (score > bestScore) {
                    bestScore = score;
                    bestDir = d;
                }
            }
        }
    }
    return bestDir;
}
