#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include "Terrain.h"
#include "TextureArray.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

struct PhysicsBall {
    Vector3 position;
    Vector3 velocity;
    float radius;
    bool active;
    Vector2D currentGrad;
    Vector3 tangentForceDir;
};

bool DrawSlider(Rectangle bounds, const char* text, float* value, float minVal, float maxVal, Color color, const char* fmt = "%.2f") {
    DrawText(text, static_cast<int>(bounds.x), static_cast<int>(bounds.y - 18), 12, LIGHTGRAY);
    DrawLine(
        static_cast<int>(bounds.x), static_cast<int>(bounds.y + bounds.height / 2),
        static_cast<int>(bounds.x + bounds.width), static_cast<int>(bounds.y + bounds.height / 2),
        DARKGRAY
    );

    float percent = (*value - minVal) / (maxVal - minVal);
    if (percent < 0.0f) percent = 0.0f;
    if (percent > 1.0f) percent = 1.0f;

    float handleX = bounds.x + percent * bounds.width;
    float handleY = bounds.y + bounds.height / 2;
    float radius = 7.0f;

    Vector2 mousePos = GetMousePosition();
    bool isHovered = CheckCollisionPointCircle(mousePos, Vector2{ handleX, handleY }, radius);
    static float* activeValue = nullptr;

    if (!IsCursorHidden() && isHovered && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        activeValue = value;
    }

    bool changed = false;
    if (activeValue == value) {
        if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
            activeValue = nullptr;
        } else {
            float mousePct = (mousePos.x - bounds.x) / bounds.width;
            if (mousePct < 0.0f) mousePct = 0.0f;
            if (mousePct > 1.0f) mousePct = 1.0f;
            float newVal = minVal + mousePct * (maxVal - minVal);
            if (newVal != *value) {
                *value = newVal;
                changed = true;
            }
        }
    }

    Color handleColor = (isHovered || activeValue == value) ? color : GRAY;
    DrawCircle(static_cast<int>(handleX), static_cast<int>(handleY), radius, handleColor);
    DrawCircleLines(static_cast<int>(handleX), static_cast<int>(handleY), radius, WHITE);
    DrawText(TextFormat(fmt, *value), static_cast<int>(bounds.x + bounds.width + 10), static_cast<int>(bounds.y + 2), 12, WHITE);

    return changed;
}

bool DrawButton(Rectangle bounds, const char* text, bool selected, Color color) {
    Vector2 mousePos = GetMousePosition();
    bool isHovered = CheckCollisionPointRec(mousePos, bounds);

    Color boxColor = selected ? color : (isHovered ? DARKGRAY : ColorAlpha(BLACK, 0.45f));
    DrawRectangleRec(bounds, boxColor);
    DrawRectangleLinesEx(bounds, 1.0f, selected ? WHITE : GRAY);

    int textWidth = MeasureText(text, 12);
    DrawText(
        text,
        static_cast<int>(bounds.x + (bounds.width - textWidth) / 2),
        static_cast<int>(bounds.y + (bounds.height - 12) / 2),
        12,
        WHITE
    );

    return !IsCursorHidden() && isHovered && IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
}

static Texture2D BuildWorldMapTexture(const Terrain& planeta, int w, int h) {
    Image img = planeta.generateWorldMapImage(w, h);
    Texture2D tex = LoadTextureFromImage(img);
    UnloadImage(img);
    SetTextureFilter(tex, TEXTURE_FILTER_BILINEAR);
    SetTextureWrap(tex, TEXTURE_WRAP_REPEAT);
    return tex;
}

static bool LoadTerrainTextureArrays(int texSize, unsigned int& outAlbedoArr, unsigned int& outNormalArr, Vector3 outAvgColors[5]) {
    UnloadTexture2DArray(outAlbedoArr);
    UnloadTexture2DArray(outNormalArr);
    outAlbedoArr = 0;
    outNormalArr = 0;
    if (texSize <= 0) return false;

    const char* names[5] = { "grass", "sand", "rock", "steppe", "snow" };
    const size_t layerPixels = static_cast<size_t>(texSize) * static_cast<size_t>(texSize);
    std::vector<unsigned char> albedoBuf(layerPixels * 4 * 5, 255);
    std::vector<unsigned char> normalBuf(layerPixels * 4 * 5, 128);

    auto loadResized = [texSize](const std::string& path) -> Image {
        if (!FileExists(path.c_str())) return Image{ 0 };
        Image img = LoadImage(path.c_str());
        if (!img.data) return Image{ 0 };
        if (img.width != texSize || img.height != texSize) {
            ImageResize(&img, texSize, texSize);
        }
        ImageFormat(&img, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
        return img;
    };

    for (int l = 0; l < 5; ++l) {
        std::string base = std::string("assets/textures_src/") + names[l] + "/";
        Image diff = loadResized(base + "Diffuse.jpg");
        Image disp = loadResized(base + "Displacement.jpg");
        Image norm = loadResized(base + "nor_gl.jpg");
        Image rough = loadResized(base + "Rough.jpg");

        if (!diff.data) {
            if (disp.data) UnloadImage(disp);
            if (norm.data) UnloadImage(norm);
            if (rough.data) UnloadImage(rough);
            return false;
        }

        const unsigned char* pDiff = static_cast<const unsigned char*>(diff.data);
        const unsigned char* pDisp = disp.data ? static_cast<const unsigned char*>(disp.data) : nullptr;
        const unsigned char* pNorm = norm.data ? static_cast<const unsigned char*>(norm.data) : nullptr;
        const unsigned char* pRough = rough.data ? static_cast<const unsigned char*>(rough.data) : nullptr;

        unsigned char* dstA = albedoBuf.data() + l * layerPixels * 4;
        unsigned char* dstN = normalBuf.data() + l * layerPixels * 4;

        double sumR = 0.0, sumG = 0.0, sumB = 0.0;
        for (size_t i = 0; i < layerPixels; ++i) {
            size_t idx = i * 4;
            unsigned char r = pDiff[idx + 0];
            unsigned char g = pDiff[idx + 1];
            unsigned char b = pDiff[idx + 2];
            dstA[idx + 0] = r;
            dstA[idx + 1] = g;
            dstA[idx + 2] = b;
            dstA[idx + 3] = pDisp ? pDisp[idx + 0] : 128;

            // Promedio tras la curva gamma del shader (pow(x, 1.22)) para empate exacto lejos/cerca
            sumR += std::pow(static_cast<double>(r) / 255.0, 1.22);
            sumG += std::pow(static_cast<double>(g) / 255.0, 1.22);
            sumB += std::pow(static_cast<double>(b) / 255.0, 1.22);

            dstN[idx + 0] = pNorm ? pNorm[idx + 0] : 128;
            dstN[idx + 1] = pNorm ? pNorm[idx + 1] : 128;
            dstN[idx + 2] = pRough ? pRough[idx + 0] : 200;
            dstN[idx + 3] = 255;
        }
        double invN = 1.0 / static_cast<double>(layerPixels);
        outAvgColors[l] = Vector3{
            static_cast<float>(sumR * invN),
            static_cast<float>(sumG * invN),
            static_cast<float>(sumB * invN)
        };

        UnloadImage(diff);
        if (disp.data) UnloadImage(disp);
        if (norm.data) UnloadImage(norm);
        if (rough.data) UnloadImage(rough);
    }

    // Albedo+Height comprimido DXT5 (ahorra ~4x VRAM), Normal+Roughness RGBA8 sin compresión para mantener nitidez
    outAlbedoArr = CreateTexture2DArrayRGBA(texSize, texSize, 5, albedoBuf.data(), true);
    outNormalArr = CreateTexture2DArrayRGBA(texSize, texSize, 5, normalBuf.data(), false);
    return (outAlbedoArr != 0 && outNormalArr != 0);
}

static inline bool IsPointInFrustum(Vector3 p, float r, float maxDist, const CameraFrustum& f) {
    float vx = p.x - f.camPos.x;
    float vy = p.y - f.camPos.y;
    float vz = p.z - f.camPos.z;
    float z = vx * f.forward.x + vy * f.forward.y + vz * f.forward.z;
    if (z < -r || z > maxDist + r) return false;
    float x = std::abs(vx * f.right.x + vy * f.right.y + vz * f.right.z);
    if (x * f.nx - z * f.nzH > r) return false;
    float y = std::abs(vx * f.up.x + vy * f.up.y + vz * f.up.z);
    if (y * f.ny - z * f.nzV > r) return false;
    return true;
}

static void FilterPropsByFrustum(const PropInstanceLists& src, const CameraFrustum& f, PropInstanceLists& dst) {
    auto filterVec = [&](const std::vector<Matrix>& in, std::vector<Matrix>& out, float r, float maxDist) {
        out.clear();
        for (const Matrix& m : in) {
            Vector3 p = { m.m12, m.m13, m.m14 };
            if (IsPointInFrustum(p, r, maxDist, f)) out.push_back(m);
        }
    };
    filterVec(src.grass, dst.grass, 1.2f, 65.0f);
    filterVec(src.flowers, dst.flowers, 1.2f, 65.0f);
    filterVec(src.reeds, dst.reeds, 1.8f, 70.0f);
    filterVec(src.bushes, dst.bushes, 2.5f, 250.0f);
    filterVec(src.rocks, dst.rocks, 4.0f, 450.0f);
    filterVec(src.oakTrunks, dst.oakTrunks, 9.5f, 450.0f);
    filterVec(src.oakCanopies, dst.oakCanopies, 9.5f, 450.0f);
    filterVec(src.pineTrunks, dst.pineTrunks, 10.5f, 450.0f);
    filterVec(src.pineCanopies, dst.pineCanopies, 10.5f, 450.0f);
}

// Dibuja un stickman minimalista de 1.8 m reales en coordenadas locales del plano tangente
static void DrawAdventurer3D(Vector3 feetPos, Vector3 upDir, Vector3 avatarFwd, float stridePhase, float speedRatio, bool isGrounded, bool isGliding, bool inWater, float leanAngle) {
    Vector3 fwd = Vector3Normalize(Vector3Subtract(avatarFwd, Vector3Scale(upDir, Vector3DotProduct(avatarFwd, upDir))));
    if (Vector3Length(fwd) < 0.001f) {
        Vector3 ref = (std::abs(upDir.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
        fwd = Vector3Normalize(Vector3CrossProduct(ref, upDir));
    }
    Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, upDir));

    Vector3 tiltedUp = Vector3Normalize(Vector3Add(upDir, Vector3Scale(right, leanAngle * 2.5f)));
    right = Vector3Normalize(Vector3CrossProduct(fwd, tiltedUp));
    fwd = Vector3Normalize(Vector3CrossProduct(tiltedUp, right));

    Matrix mat = {
        right.x, tiltedUp.x, fwd.x, feetPos.x,
        right.y, tiltedUp.y, fwd.y, feetPos.y,
        right.z, tiltedUp.z, fwd.z, feetPos.z,
        0.0f,    0.0f,       0.0f,  1.0f
    };

    float legSwing = (isGrounded && !inWater) ? sinf(stridePhase) * 0.38f * speedRatio : (isGliding ? 0.10f : 0.25f);
    float armSwing = isGliding ? 0.0f : (-legSwing * 0.9f);

    const Color colStick  = { 24, 24, 28, 255 };
    const Color colGlider = { 236, 224, 192, 255 };
    const Color colFrame  = { 92, 58, 34, 255 };

    rlPushMatrix();
    rlMultMatrixf(MatrixToFloat(mat));

    // Cabeza (1.48 m .. 1.80 m)
    DrawSphere(Vector3{ 0.0f, 1.64f, 0.0f }, 0.16f, colStick);

    // Columna / Torso (0.78 m .. 1.48 m)
    DrawCylinderEx(Vector3{ 0.0f, 0.78f, 0.0f }, Vector3{ 0.0f, 1.48f, 0.0f }, 0.04f, 0.04f, 8, colStick);

    // Piernas (0.00 m .. 0.78 m)
    for (int side = -1; side <= 1; side += 2) {
        float lx = side * 0.12f;
        float swing = (side < 0) ? legSwing : -legSwing;
        Vector3 hip  = { 0.0f, 0.78f, 0.0f };
        Vector3 foot = { lx, 0.03f + std::abs(swing) * 0.12f, swing * 0.75f };
        DrawCylinderEx(foot, hip, 0.035f, 0.035f, 6, colStick);
    }

    // Brazos
    Vector3 shoulders = { 0.0f, 1.36f, 0.0f };
    for (int side = -1; side <= 1; side += 2) {
        Vector3 hand;
        if (isGliding) {
            hand = Vector3{ side * 0.42f, 1.86f, 0.05f };
        } else {
            float s = (side < 0) ? armSwing : -armSwing;
            hand = Vector3{ side * 0.24f, 0.88f + std::abs(s) * 0.10f, s * 0.65f };
        }
        DrawCylinderEx(hand, shoulders, 0.03f, 0.03f, 6, colStick);
    }

    // Paravela simple al planear
    if (isGliding) {
        DrawCylinderEx(Vector3{ -0.42f, 1.86f, 0.05f }, Vector3{ 0.42f, 1.86f, 0.05f }, 0.025f, 0.025f, 6, colFrame);
        DrawCube(Vector3{ 0.0f, 2.02f, -0.04f }, 2.35f, 0.035f, 1.05f, colGlider);
        DrawCubeWires(Vector3{ 0.0f, 2.02f, -0.04f }, 2.35f, 0.035f, 1.05f, colFrame);
    }

    rlPopMatrix();
}

// --- CONSTRUCTORES DE MALLAS PROCEDURALES PARA INSTANCING (estilo BotW + Leaf Cards + UVs) ---
static void AddTriFull(std::vector<float>& verts, std::vector<float>& norms, std::vector<float>& uvs, std::vector<unsigned char>& cols,
                       Vector3 a, Vector3 b, Vector3 c,
                       Vector3 na, Vector3 nb, Vector3 nc,
                       Vector2 uva, Vector2 uvb, Vector2 uvc,
                       Color ca, Color cb, Color cc) {
    Vector3 pts[3] = { a, b, c };
    Vector3 nms[3] = { na, nb, nc };
    Vector2 tcs[3] = { uva, uvb, uvc };
    Color cs[3] = { ca, cb, cc };
    for (int i = 0; i < 3; ++i) {
        verts.push_back(pts[i].x); verts.push_back(pts[i].y); verts.push_back(pts[i].z);
        norms.push_back(nms[i].x); norms.push_back(nms[i].y); norms.push_back(nms[i].z);
        uvs.push_back(tcs[i].x); uvs.push_back(tcs[i].y);
        cols.push_back(cs[i].r); cols.push_back(cs[i].g); cols.push_back(cs[i].b); cols.push_back(cs[i].a);
    }
}

static void AddTriWithColor(std::vector<float>& verts, std::vector<float>& norms, std::vector<float>& uvs, std::vector<unsigned char>& cols,
                            Vector3 a, Vector3 b, Vector3 c, Color ca, Color cb, Color cc,
                            Vector2 uva = { 0, 0 }, Vector2 uvb = { 1, 0 }, Vector2 uvc = { 0, 1 }) {
    Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(c, a)));
    if (Vector3Length(n) < 0.001f) n = Vector3{ 0, 1, 0 };
    AddTriFull(verts, norms, uvs, cols, a, b, c, n, n, n, uva, uvb, uvc, ca, cb, cc);
}

static Mesh UploadDynamicTriMesh(const std::vector<float>& verts, const std::vector<float>& norms,
                                 const std::vector<float>& uvs, const std::vector<unsigned char>& cols) {
    Mesh m = { 0 };
    int vCount = static_cast<int>(verts.size() / 3);
    m.vertexCount = vCount;
    m.triangleCount = vCount / 3;
    m.vertices  = static_cast<float*>(MemAlloc(static_cast<unsigned int>(verts.size() * sizeof(float))));
    m.normals   = static_cast<float*>(MemAlloc(static_cast<unsigned int>(norms.size() * sizeof(float))));
    m.texcoords = static_cast<float*>(MemAlloc(static_cast<unsigned int>(uvs.size() * sizeof(float))));
    m.colors    = static_cast<unsigned char*>(MemAlloc(static_cast<unsigned int>(cols.size() * sizeof(unsigned char))));
    for (size_t i = 0; i < verts.size(); ++i) m.vertices[i]  = verts[i];
    for (size_t i = 0; i < norms.size(); ++i) m.normals[i]   = norms[i];
    for (size_t i = 0; i < uvs.size();   ++i) m.texcoords[i] = uvs[i];
    for (size_t i = 0; i < cols.size();  ++i) m.colors[i]    = cols[i];
    UploadMesh(&m, false);
    return m;
}

// Hierba estilizada BotW: 9 briznas curvadas cónicas (r=altura 0..1, g=variación, b=AO)
static Mesh BuildGrassTuftMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    const int blades = 9;
    for (int i = 0; i < blades; ++i) {
        float ang = i * 2.39996f;
        float rad = (i == 0) ? 0.04f : (0.14f + (i % 3) * 0.09f);
        float bx = cosf(ang) * rad, bz = sinf(ang) * rad;
        float dirX = cosf(ang + 0.35f), dirZ = sinf(ang + 0.35f);
        float rx = -dirZ, rz = dirX;
        float w0 = 0.052f, w1 = 0.032f;
        float h = 0.42f + (i % 4) * 0.08f;
        float lean = 0.16f + (i % 3) * 0.08f;

        Vector3 bL = { bx - rx * w0, 0.0f, bz - rz * w0 };
        Vector3 bR = { bx + rx * w0, 0.0f, bz + rz * w0 };
        Vector3 mL = { bx + dirX * (lean * 0.35f) - rx * w1, h * 0.52f, bz + dirZ * (lean * 0.35f) - rz * w1 };
        Vector3 mR = { bx + dirX * (lean * 0.35f) + rx * w1, h * 0.52f, bz + dirZ * (lean * 0.35f) + rz * w1 };
        Vector3 tip = { bx + dirX * lean, h, bz + dirZ * lean };

        unsigned char var = static_cast<unsigned char>(205 + (i * 17) % 50);
        Color c0 = { 0, var, 145, 255 };
        Color c1 = { 135, var, 215, 255 };
        Color c2 = { 255, var, 255, 255 };

        Vector3 nUp = Vector3Normalize(Vector3{ dirX * 0.35f, 1.0f, dirZ * 0.35f });
        AddTriFull(v, n, u, c, bL, bR, mL, nUp, nUp, nUp, {0,0}, {1,0}, {0,0.5f}, c0, c0, c1);
        AddTriFull(v, n, u, c, bR, mR, mL, nUp, nUp, nUp, {1,0}, {1,0.5f}, {0,0.5f}, c0, c1, c1);
        AddTriFull(v, n, u, c, mL, mR, tip, nUp, nUp, nUp, {0,0.5f}, {1,0.5f}, {0.5f,1}, c1, c1, c2);
        // Cara trasera
        AddTriFull(v, n, u, c, bR, bL, mL, nUp, nUp, nUp, {1,0}, {0,0}, {0,0.5f}, c0, c0, c1);
        AddTriFull(v, n, u, c, mR, bR, mL, nUp, nUp, nUp, {1,0.5f}, {1,0}, {0,0.5f}, c1, c0, c1);
        AddTriFull(v, n, u, c, mR, mL, tip, nUp, nUp, nUp, {1,0.5f}, {0,0.5f}, {0.5f,1}, c1, c1, c2);
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

static void AppendCurvedCard(std::vector<float>& v, std::vector<float>& n, std::vector<float>& u, std::vector<unsigned char>& c,
                             Vector3 center, Vector3 rightAxis, Vector3 upAxis, float halfW, float height,
                             float u0, float vTop, float u1, float vBot, Vector3 normCenter, float aoBot, float aoTop) {
    Vector3 fwd = Vector3Normalize(Vector3CrossProduct(rightAxis, upAxis));
    float bend = halfW * 0.24f;
    Vector3 bL = Vector3Subtract(center, Vector3Scale(rightAxis, halfW));
    Vector3 bC = Vector3Add(center, Vector3Scale(fwd, bend));
    Vector3 bR = Vector3Add(center, Vector3Scale(rightAxis, halfW));
    Vector3 topOff = Vector3Scale(upAxis, height);
    Vector3 tL = Vector3Add(bL, topOff);
    Vector3 tC = Vector3Add(bC, topOff);
    Vector3 tR = Vector3Add(bR, topOff);

    auto sphNorm = [&](Vector3 p) {
        Vector3 d = Vector3Subtract(p, normCenter);
        return (Vector3Length(d) > 0.001f) ? Vector3Normalize(d) : Vector3{ 0, 1, 0 };
    };
    unsigned char a0 = static_cast<unsigned char>(Clamp(aoBot, 0.0f, 1.0f) * 255.0f);
    unsigned char a1 = static_cast<unsigned char>(Clamp(aoTop, 0.0f, 1.0f) * 255.0f);
    Color cB = { a0, a0, a0, 255 };
    Color cT = { a1, a1, a1, 255 };
    float uMid = 0.5f * (u0 + u1);

    AddTriFull(v, n, u, c, bL, bC, tL, sphNorm(bL), sphNorm(bC), sphNorm(tL), {u0, vBot}, {uMid, vBot}, {u0, vTop}, cB, cB, cT);
    AddTriFull(v, n, u, c, bC, tC, tL, sphNorm(bC), sphNorm(tC), sphNorm(tL), {uMid, vBot}, {uMid, vTop}, {u0, vTop}, cB, cT, cT);
    AddTriFull(v, n, u, c, bC, bR, tC, sphNorm(bC), sphNorm(bR), sphNorm(tC), {uMid, vBot}, {u1, vBot}, {uMid, vTop}, cB, cB, cT);
    AddTriFull(v, n, u, c, bR, tR, tC, sphNorm(bR), sphNorm(tR), sphNorm(tC), {u1, vBot}, {u1, vTop}, {uMid, vTop}, cB, cT, cT);
}

// Flores silvestres en tarjetas cruzadas (cuadrante 0,1 del atlas)
static Mesh BuildFlowerTuftMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    for (int i = 0; i < 3; ++i) {
        float ang = i * (3.14159265f / 3.0f) + 0.15f;
        Vector3 r = { cosf(ang), 0.0f, sinf(ang) };
        Vector3 up = { 0.0f, 1.0f, 0.0f };
        AppendCurvedCard(v, n, u, c, {0, 0, 0}, r, up, 0.42f, 0.72f, 0.02f, 0.52f, 0.48f, 0.98f, {0, 0.1f, 0}, 0.75f, 1.0f);
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

// Juncos y carrizos de orilla (cuadrante 1,1 del atlas)
static Mesh BuildReedMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    for (int i = 0; i < 3; ++i) {
        float ang = i * (3.14159265f / 3.0f);
        Vector3 r = { cosf(ang), 0.0f, sinf(ang) };
        Vector3 up = { 0.0f, 1.0f, 0.0f };
        AppendCurvedCard(v, n, u, c, {0, 0, 0}, r, up, 0.56f, 1.38f, 0.52f, 0.52f, 0.98f, 0.98f, {0, 0.4f, 0}, 0.65f, 1.0f);
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

// Arbusto frondoso de tarjetas con normales esféricas (cuadrante 0,0 del atlas)
static Mesh BuildBushMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    Vector3 normC = { 0.0f, 0.55f, 0.0f };
    for (int i = 0; i < 12; ++i) {
        float ang = i * 2.39996f;
        float rOff = (i < 4) ? 0.18f : 0.42f;
        float yOff = (i < 4) ? 0.25f : (0.05f + (i % 3) * 0.14f);
        Vector3 pos = { cosf(ang) * rOff, yOff, sinf(ang) * rOff };
        Vector3 right = Vector3Normalize(Vector3{ -sinf(ang), 0.18f * ((i % 2) ? 1.0f : -1.0f), cosf(ang) });
        Vector3 up = Vector3Normalize(Vector3{ cosf(ang) * 0.35f, 0.92f, sinf(ang) * 0.35f });
        AppendCurvedCard(v, n, u, c, pos, right, up, 0.68f, 1.15f, 0.02f, 0.02f, 0.48f, 0.48f, normC, 0.58f, 1.0f);
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

static Mesh BuildRockMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    const int stacks = 6, slices = 10;
    auto rockPt = [&](int st, int sl) -> Vector3 {
        float phi = (static_cast<float>(st) / stacks) * 3.14159265f;
        float theta = (static_cast<float>(sl) / slices) * 2.0f * 3.14159265f;
        float x = sinf(phi) * cosf(theta);
        float y = cosf(phi);
        float z = sinf(phi) * sinf(theta);
        float jitter = 0.78f + 0.30f * fabsf(sinf(x * 3.7f + y * 2.3f + z * 4.1f)) + 0.12f * cosf(x * 7.1f - z * 5.3f);
        return Vector3{ x * jitter, (y * 0.62f + 0.24f) * jitter, z * jitter };
    };
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            Vector3 a = rockPt(st, sl), b = rockPt(st, sl + 1), d = rockPt(st + 1, sl), e = rockPt(st + 1, sl + 1);
            auto colOf = [](Vector3 p) -> Color {
                unsigned char ao = static_cast<unsigned char>(Clamp((p.y + 0.55f) * 1.1f, 0.45f, 1.0f) * 255.0f);
                return Color{ ao, ao, ao, 255 };
            };
            AddTriWithColor(v, n, u, c, a, d, b, colOf(a), colOf(d), colOf(b));
            AddTriWithColor(v, n, u, c, b, d, e, colOf(b), colOf(d), colOf(e));
        }
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

static void AppendTaperedLimb(std::vector<float>& v, std::vector<float>& n, std::vector<float>& u, std::vector<unsigned char>& c,
                              Vector3 p0, Vector3 p1, float r0, float r1, int segs, float uvY0, float uvY1, float ao0, float ao1) {
    Vector3 axis = Vector3Subtract(p1, p0);
    if (Vector3Length(axis) < 0.001f) return;
    Vector3 dir = Vector3Normalize(axis);
    Vector3 ref = (fabsf(dir.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
    Vector3 t1 = Vector3Normalize(Vector3CrossProduct(ref, dir));
    Vector3 t2 = Vector3Normalize(Vector3CrossProduct(dir, t1));

    unsigned char c0v = static_cast<unsigned char>(ao0 * 255.0f);
    unsigned char c1v = static_cast<unsigned char>(ao1 * 255.0f);
    Color col0 = { c0v, c0v, c0v, 255 };
    Color col1 = { c1v, c1v, c1v, 255 };

    for (int i = 0; i < segs; ++i) {
        float a0 = (static_cast<float>(i) / segs) * 2.0f * 3.14159265f;
        float a1 = (static_cast<float>(i + 1) / segs) * 2.0f * 3.14159265f;
        float u0 = static_cast<float>(i) / segs;
        float u1 = static_cast<float>(i + 1) / segs;

        Vector3 n0 = Vector3Add(Vector3Scale(t1, cosf(a0)), Vector3Scale(t2, sinf(a0)));
        Vector3 n1 = Vector3Add(Vector3Scale(t1, cosf(a1)), Vector3Scale(t2, sinf(a1)));
        Vector3 b0 = Vector3Add(p0, Vector3Scale(n0, r0));
        Vector3 b1 = Vector3Add(p0, Vector3Scale(n1, r0));
        Vector3 tp0 = Vector3Add(p1, Vector3Scale(n0, r1));
        Vector3 tp1 = Vector3Add(p1, Vector3Scale(n1, r1));

        AddTriFull(v, n, u, c, b0, tp0, b1, n0, n0, n1, {u0, uvY0}, {u0, uvY1}, {u1, uvY0}, col0, col1, col0);
        AddTriFull(v, n, u, c, b1, tp0, tp1, n1, n0, n1, {u1, uvY0}, {u0, uvY1}, {u1, uvY1}, col0, col1, col1);
    }
}

// Tronco orgánico con ramas primarias para roble/frondoso (UVs de corteza)
static Mesh BuildOakTrunkMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    Vector3 p0 = { 0.0f, 0.0f, 0.0f };
    Vector3 p1 = { 0.10f, 1.8f, 0.05f };
    Vector3 p2 = { 0.05f, 3.6f, -0.05f };
    AppendTaperedLimb(v, n, u, c, p0, p1, 0.42f, 0.28f, 8, 0.0f, 1.2f, 0.58f, 0.88f);
    AppendTaperedLimb(v, n, u, c, p1, p2, 0.28f, 0.16f, 8, 1.2f, 2.4f, 0.88f, 0.95f);

    // 4 ramas principales hacia los racimos de la copa
    AppendTaperedLimb(v, n, u, c, p2, { 0.0f, 4.9f, 0.0f }, 0.16f, 0.07f, 6, 0.0f, 1.0f, 0.85f, 0.70f);
    AppendTaperedLimb(v, n, u, c, { 0.07f, 2.7f, 0.0f }, { 1.15f, 4.3f, 0.65f }, 0.16f, 0.06f, 6, 0.0f, 1.2f, 0.85f, 0.72f);
    AppendTaperedLimb(v, n, u, c, { 0.06f, 2.9f, -0.02f }, { -1.05f, 4.4f, -0.70f }, 0.15f, 0.06f, 6, 0.0f, 1.2f, 0.85f, 0.72f);
    AppendTaperedLimb(v, n, u, c, { 0.05f, 3.1f, 0.0f }, { -0.55f, 4.5f, 0.95f }, 0.12f, 0.05f, 5, 0.0f, 1.0f, 0.85f, 0.72f);
    return UploadDynamicTriMesh(v, n, u, c);
}

// Copa de roble formada por 38 Leaf Cards con normales esféricas (cuadrante 0,0)
static Mesh BuildOakCanopyMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    auto addLobe = [&](Vector3 lobeCenter, float radius, int count) {
        for (int i = 0; i < count; ++i) {
            float y = 1.0f - 2.0f * (i + 0.5f) / static_cast<float>(count);
            float r = sqrtf(std::max(0.0f, 1.0f - y * y));
            float th = i * 2.39996f;
            Vector3 dir = { r * cosf(th), y * 0.78f, r * sinf(th) };
            Vector3 cardPos = Vector3Add(lobeCenter, Vector3Scale(dir, radius * 0.55f));
            Vector3 right = Vector3Normalize(Vector3CrossProduct({0, 1, 0.05f}, Vector3{ dir.x + 0.01f, 0.0f, dir.z + 0.02f }));
            Vector3 up = Vector3Normalize(Vector3Add(Vector3{ 0, 1, 0 }, Vector3Scale(dir, 0.45f)));
            AppendCurvedCard(v, n, u, c, Vector3Subtract(cardPos, Vector3Scale(up, 0.65f)),
                             right, up, radius * 0.62f, radius * 1.18f,
                             0.02f, 0.02f, 0.48f, 0.48f, lobeCenter, 0.55f, 1.0f);
        }
    };
    addLobe({  0.0f, 5.25f,  0.0f }, 1.95f, 16);
    addLobe({  1.25f, 4.35f,  0.70f }, 1.45f, 11);
    addLobe({ -1.10f, 4.45f, -0.75f }, 1.48f, 11);
    return UploadDynamicTriMesh(v, n, u, c);
}

static Mesh BuildPineTrunkMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    AppendTaperedLimb(v, n, u, c, {0, 0, 0}, {0, 4.4f, 0}, 0.34f, 0.20f, 8, 0.0f, 2.0f, 0.55f, 0.85f);
    AppendTaperedLimb(v, n, u, c, {0, 4.4f, 0}, {0, 8.6f, 0}, 0.20f, 0.05f, 7, 2.0f, 4.0f, 0.85f, 0.90f);
    return UploadDynamicTriMesh(v, n, u, c);
}

// Copa de pino con 32 ramas/cards radiales en 5 pisos (cuadrante 1,0)
static Mesh BuildPineCanopyMesh() {
    std::vector<float> v, n, u;
    std::vector<unsigned char> c;
    Vector3 normC = { 0.0f, 5.2f, 0.0f };
    const float tiers[5] = { 2.4f, 3.8f, 5.2f, 6.5f, 7.7f };
    const float radii[5] = { 2.05f, 1.75f, 1.42f, 1.08f, 0.72f };
    const int counts[5]  = { 8, 7, 7, 6, 4 };

    for (int t = 0; t < 5; ++t) {
        for (int i = 0; i < counts[t]; ++i) {
            float ang = (static_cast<float>(i) / counts[t]) * 2.0f * 3.14159265f + t * 0.45f;
            Vector3 outDir = { cosf(ang), 0.0f, sinf(ang) };
            Vector3 right = { -sinf(ang), 0.0f, cosf(ang) };
            // Rama inclinada hacia afuera y arriba para formar silueta cónica orgánica
            Vector3 up = Vector3Normalize(Vector3{ outDir.x * 0.88f, 0.52f, outDir.z * 0.88f });
            Vector3 basePos = { outDir.x * 0.14f, tiers[t], outDir.z * 0.14f };
            AppendCurvedCard(v, n, u, c, basePos, right, up, radii[t] * 0.56f, radii[t] * 1.28f,
                             0.52f, 0.02f, 0.98f, 0.48f, normC, 0.52f, 1.0f);
        }
    }
    return UploadDynamicTriMesh(v, n, u, c);
}

int main() {
    const int screenWidth = 1280;
    const int screenHeight = 720;
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(screenWidth, screenHeight, "Planeta Cube-Sphere (R=10km) - Atlas, Costas y Valles");
    DisableCursor();

    unsigned int currentSeed = 12345;
    const float fixedScale = 1.0f;
    float uiLodFactor = 2.4f;
    float uiGravity = 9.81f;
    float uiFriction = 0.45f;
    float uiSpeedMult = 1.0f;
    int uiFPSLimitTab = 2;
    bool renderWater = true;
    bool renderProps = true;
    int mapMode = 1; // 0: oculto, 1: minimapa esquina, 2: mapamundi grande centrado

    SetTargetFPS(144);

    // Mínimo 62% de tierra firme garantizado en toda seed
    Terrain planeta(currentSeed, fixedScale, 0.62f);
    planeta.setLodFactor(uiLodFactor);

    Texture2D worldMapTex = BuildWorldMapTexture(planeta, 512, 256);

    // --- SHADER DE MINIMAPA GLOBO ORTOGRÁFICO (Sin deformación polar, centrado en el jugador) ---
    const char* globeFS =
        "#version 330\n"
        "in vec2 fragTexCoord;\n"
        "in vec4 fragColor;\n"
        "out vec4 finalColor;\n"
        "uniform sampler2D texture0;\n"
        "uniform vec3 uCamUp;\n"
        "uniform vec3 uCamForward;\n"
        "uniform vec3 uCamRight;\n"
        "void main() {\n"
        "    vec2 p = fragTexCoord * 2.0 - 1.0;\n"
        "    float r2 = dot(p, p);\n"
        "    if (r2 > 1.0) discard;\n"
        "\n"
        "    float pz = sqrt(max(0.0, 1.0 - r2));\n"
        "    // Zoom suave (~1.4x) para ver el hemisferio alrededor del jugador con claridad\n"
        "    vec3 localOffset = uCamRight * (p.x * 0.72) + uCamForward * (-p.y * 0.72);\n"
        "    float zSphere = sqrt(max(0.05, 1.0 - dot(localOffset, localOffset) * 0.65));\n"
        "    vec3 dir = normalize(uCamUp * zSphere + localOffset);\n"
        "\n"
        "    const float PI = 3.14159265;\n"
        "    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;\n"
        "    float v = clamp((0.5 * PI - asin(clamp(dir.y, -1.0, 1.0))) / PI, 0.002, 0.998);\n"
        "\n"
        "    vec3 mapCol = texture(texture0, vec2(u, v)).rgb;\n"
        "    // Iluminación esférica sutil + borde atmosférico del globo\n"
        "    float sphereShade = 0.68 + 0.32 * pz;\n"
        "    float rim = smoothstep(0.84, 1.0, sqrt(r2));\n"
        "    vec3 col = mix(mapCol * sphereShade, vec3(0.45, 0.72, 0.96), rim * 0.45);\n"
        "    finalColor = vec4(col, 1.0);\n"
        "}\n";

    Shader globeShader = LoadShaderFromMemory(nullptr, globeFS);
    int gCamUpLoc = GetShaderLocation(globeShader, "uCamUp");
    int gCamForwardLoc = GetShaderLocation(globeShader, "uCamForward");
    int gCamRightLoc = GetShaderLocation(globeShader, "uCamRight");

    const char* terrainVS =
        "#version 330\n"
        "in vec3 vertexPosition;\n"
        "in vec3 vertexNormal;\n"
        "in vec4 vertexColor;\n"
        "out vec3 fragWorldPos;\n"
        "out vec3 fragNormal;\n"
        "out vec4 fragColor;\n"
        "uniform mat4 mvp;\n"
        "void main() {\n"
        "    fragWorldPos = vertexPosition;\n"
        "    fragNormal = normalize(vertexNormal);\n"
        "    fragColor = vertexColor;\n"
        "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
        "}\n";

    const char* terrainFS =
        "#version 330\n"
        "in vec3 fragWorldPos;\n"
        "in vec3 fragNormal;\n"
        "in vec4 fragColor;\n"
        "out vec4 finalColor;\n"
        "uniform vec3 viewPos;\n"
        "uniform vec3 sunDir;\n"
        "uniform vec3 atmoColor;\n"
        "uniform float atmoDensity;\n"
        "uniform int uHasTextures;\n"
        "uniform vec3 uTexAvgColors[5];\n"
        "uniform sampler2DArray uAlbedoArr;\n"
        "uniform sampler2DArray uNormalArr;\n"
        "\n"
        "float hash31(vec3 p) {\n"
        "    p = fract(p * 0.1031);\n"
        "    p += dot(p, p.yzx + 33.33);\n"
        "    return fract((p.x + p.y) * p.z);\n"
        "}\n"
        "float valueNoise3D(vec3 x) {\n"
        "    vec3 i = floor(x);\n"
        "    vec3 f = fract(x);\n"
        "    f = f * f * (3.0 - 2.0 * f);\n"
        "    return mix(\n"
        "        mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), f.x),\n"
        "            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),\n"
        "        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),\n"
        "            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),\n"
        "        f.z);\n"
        "}\n"
        "\n"
        "vec2 rotUV(vec2 uv, float c, float s) {\n"
        "    return vec2(uv.x * c - uv.y * s, uv.x * s + uv.y * c);\n"
        "}\n"
        "\n"
        "vec4 sampleTriAlbedo(int layer, vec3 pos, vec3 tw, float sc, vec2 warp, bool fullTri, bool rotated) {\n"
        "    vec2 uvX = pos.zy * sc + warp;\n"
        "    vec2 uvY = pos.xz * sc + warp;\n"
        "    vec2 uvZ = pos.xy * sc + warp;\n"
        "    if (rotated) {\n"
        "        const float c = 0.78801, s = 0.61566; // ~38 grados\n"
        "        uvX = rotUV(uvX, c, s) + vec2(3.71, 1.93);\n"
        "        uvY = rotUV(uvY, c, s) + vec2(2.17, 5.41);\n"
        "        uvZ = rotUV(uvZ, c, s) + vec2(4.83, 0.79);\n"
        "    }\n"
        "    if (!fullTri) {\n"
        "        if (tw.y >= tw.x && tw.y >= tw.z) return texture(uAlbedoArr, vec3(uvY, float(layer)));\n"
        "        if (tw.x >= tw.z) return texture(uAlbedoArr, vec3(uvX, float(layer)));\n"
        "        return texture(uAlbedoArr, vec3(uvZ, float(layer)));\n"
        "    }\n"
        "    vec4 res = vec4(0.0);\n"
        "    if (tw.x > 0.06) res += texture(uAlbedoArr, vec3(uvX, float(layer))) * tw.x;\n"
        "    if (tw.y > 0.06) res += texture(uAlbedoArr, vec3(uvY, float(layer))) * tw.y;\n"
        "    if (tw.z > 0.06) res += texture(uAlbedoArr, vec3(uvZ, float(layer))) * tw.z;\n"
        "    return res;\n"
        "}\n"
        "\n"
        "vec3 sampleTriNormalRough(int layer, vec3 pos, vec3 N0, vec3 tw, float sc, vec2 warp, out float outRough) {\n"
        "    vec2 uvX = pos.zy * sc + warp;\n"
        "    vec2 uvY = pos.xz * sc + warp;\n"
        "    vec2 uvZ = pos.xy * sc + warp;\n"
        "    vec3 nSum = vec3(0.0);\n"
        "    float rSum = 0.0;\n"
        "    if (tw.x > 0.07) {\n"
        "        vec3 s = texture(uNormalArr, vec3(uvX, float(layer))).rgb;\n"
        "        vec2 n = (s.xy * 2.0 - 1.0) * 1.40;\n"
        "        nSum += vec3(N0.x, N0.y + n.y, N0.z + n.x) * tw.x;\n"
        "        rSum += s.z * tw.x;\n"
        "    }\n"
        "    if (tw.y > 0.07) {\n"
        "        vec3 s = texture(uNormalArr, vec3(uvY, float(layer))).rgb;\n"
        "        vec2 n = (s.xy * 2.0 - 1.0) * 1.40;\n"
        "        nSum += vec3(N0.x + n.x, N0.y, N0.z + n.y) * tw.y;\n"
        "        rSum += s.z * tw.y;\n"
        "    }\n"
        "    if (tw.z > 0.07) {\n"
        "        vec3 s = texture(uNormalArr, vec3(uvZ, float(layer))).rgb;\n"
        "        vec2 n = (s.xy * 2.0 - 1.0) * 1.40;\n"
        "        nSum += vec3(N0.x + n.x, N0.y + n.y, N0.z) * tw.z;\n"
        "        rSum += s.z * tw.z;\n"
        "    }\n"
        "    outRough = rSum;\n"
        "    return normalize(nSum);\n"
        "}\n"
        "\n"
        "vec3 aces(vec3 x) {\n"
        "    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);\n"
        "}\n"
        "\n"
        "void main() {\n"
        "    vec3 N0 = normalize(fragNormal);\n"
        "    vec3 L = normalize(sunDir);\n"
        "    vec3 V = normalize(viewPos - fragWorldPos);\n"
        "    vec3 radialUp = normalize(fragWorldPos);\n"
        "    float dist = length(viewPos - fragWorldPos);\n"
        "    float altAboveSea = length(fragWorldPos) - 10000.0;\n"
        "\n"
        "    float temp = fragColor.r;\n"
        "    float humidity = fragColor.g;\n"
        "    float riverWet = fragColor.b;\n"
        "    float cavityAO = fragColor.a;\n"
        "\n"
        "    float cosSlope = clamp(dot(N0, radialUp), 0.0, 1.0);\n"
        "    float slope = sqrt(max(0.0, 1.0 - cosSlope * cosSlope)) / max(cosSlope, 0.12);\n"
        "\n"
        "    // Pesos de los 5 materiales: 0=grass, 1=sand, 2=rock, 3=steppe, 4=snow\n"
        "    float shoreMask = 1.0 - smoothstep(1.5, 6.2, altAboveSea);\n"
        "    float desertMask = smoothstep(0.62, 0.80, temp) * smoothstep(0.42, 0.22, humidity);\n"
        "    float rockMask = smoothstep(0.32, 0.76, slope);\n"
        "    float snowMask = smoothstep(0.24, 0.12, temp) * smoothstep(-0.8, 3.0, altAboveSea) * (1.0 - smoothstep(0.46, 0.85, slope));\n"
        "\n"
        "    float vegWet = smoothstep(0.22, 0.48, humidity) * smoothstep(0.20, 0.42, temp);\n"
        "    float wRock = rockMask;\n"
        "    float wSnow = snowMask * (1.0 - wRock * 0.85);\n"
        "    float rem = max(0.0, 1.0 - wRock - wSnow);\n"
        "    float wSand = rem * clamp(shoreMask + desertMask * 0.92, 0.0, 1.0);\n"
        "    float remLand = max(0.0, rem - wSand);\n"
        "    float wGrass = remLand * vegWet;\n"
        "    float wSteppe = remLand * (1.0 - vegWet);\n"
        "\n"
        "    // Tinte climático compartido de forma idéntica entre textura cercana y promedio lejano (0 saltos de color)\n"
        "    vec3 tGrass  = mix(vec3(0.95, 1.08, 0.86), vec3(0.82, 1.12, 0.72), smoothstep(0.55, 0.85, temp));\n"
        "    vec3 tSand   = mix(vec3(1.0), vec3(0.55, 0.56, 0.52), smoothstep(0.5, -2.5, altAboveSea));\n"
        "    vec3 tRock   = mix(vec3(0.76, 0.78, 0.82), vec3(0.54, 0.56, 0.60), smoothstep(0.65, 1.25, slope));\n"
        "    vec3 tSteppe = mix(vec3(0.96, 0.98, 0.88), vec3(1.06, 0.96, 0.82), smoothstep(0.55, 0.85, temp));\n"
        "    vec3 tSnow   = vec3(1.02, 1.04, 1.08);\n"
        "    vec3 tints[5] = vec3[5](tGrass, tSand, tRock, tSteppe, tSnow);\n"
        "\n"
        "    vec3 macroAlbedo = uTexAvgColors[0] * tGrass * wGrass +\n"
        "                       uTexAvgColors[1] * tSand * wSand +\n"
        "                       uTexAvgColors[2] * tRock * wRock +\n"
        "                       uTexAvgColors[3] * tSteppe * wSteppe +\n"
        "                       uTexAvgColors[4] * tSnow * wSnow;\n"
        "\n"
        "    float gMacro = valueNoise3D(fragWorldPos * 0.055) * 0.62 + valueNoise3D(fragWorldPos * 0.21) * 0.38;\n"
        "    float macroShade = 0.84 + 0.32 * gMacro;\n"
        "\n"
        "    vec3 albedo = macroAlbedo;\n"
        "    vec3 N = N0;\n"
        "    float roughness = 0.85;\n"
        "\n"
        "    // LOD de texturas PBR Triplanares + Anti-tiling (warping + doble escala rotada con máscara de ruido)\n"
        "    float texFade = 1.0 - smoothstep(230.0, 390.0, dist);\n"
        "    if (uHasTextures == 1 && texFade > 0.01) {\n"
        "        float weights[5] = float[5](wGrass, wSand, wRock, wSteppe, wSnow);\n"
        "        int i0 = 0, i1 = 2;\n"
        "        float w0 = -1.0, w1 = -1.0;\n"
        "        for (int k = 0; k < 5; ++k) {\n"
        "            if (weights[k] > w0) { w1 = w0; i1 = i0; w0 = weights[k]; i0 = k; }\n"
        "            else if (weights[k] > w1) { w1 = weights[k]; i1 = k; }\n"
        "        }\n"
        "\n"
        "        vec3 tw = pow(abs(N0), vec3(4.5));\n"
        "        tw /= max(tw.x + tw.y + tw.z, 0.0001);\n"
        "        bool fullTri = (dist < 85.0);\n"
        "        float normFade = 1.0 - smoothstep(35.0, 62.0, dist);\n"
        "\n"
        "        vec2 uvWarp = (vec2(\n"
        "            valueNoise3D(fragWorldPos * 0.042),\n"
        "            valueNoise3D(fragWorldPos * 0.042 + vec3(31.7, 14.2, 8.9))\n"
        "        ) - 0.5) * 0.28;\n"
        "        float antiTileMix = smoothstep(0.24, 0.76, valueNoise3D(fragWorldPos * 0.058 + vec3(9.4)));\n"
        "\n"
        "        const float scNear = 0.115;\n"
        "        const float scFar  = 0.031;\n"
        "\n"
        "        vec4 a0 = sampleTriAlbedo(i0, fragWorldPos, tw, scNear, uvWarp, fullTri, false);\n"
        "        if (dist < 280.0) {\n"
        "            vec4 a0Rot = sampleTriAlbedo(i0, fragWorldPos, tw, scFar, -uvWarp * 0.7, false, true);\n"
        "            a0 = mix(a0, a0Rot, antiTileMix * 0.72);\n"
        "        }\n"
        "\n"
        "        vec3 texAlb = pow(a0.rgb, vec3(1.22)) * tints[i0];\n"
        "        float texRough = 0.85;\n"
        "        vec3 texN = N0;\n"
        "\n"
        "        if (normFade > 0.02) {\n"
        "            texN = sampleTriNormalRough(i0, fragWorldPos, N0, tw, scNear, uvWarp, texRough);\n"
        "        }\n"
        "\n"
        "        if (w1 > 0.03) {\n"
        "            vec4 a1 = sampleTriAlbedo(i1, fragWorldPos, tw, scNear, uvWarp, fullTri, false);\n"
        "            if (dist < 280.0) {\n"
        "                vec4 a1Rot = sampleTriAlbedo(i1, fragWorldPos, tw, scFar, -uvWarp * 0.7, false, true);\n"
        "                a1 = mix(a1, a1Rot, antiTileMix * 0.72);\n"
        "            }\n"
        "            // Height-based splat blending para bordes nítidos entre roca, arena y pasto\n"
        "            float depth = 0.16;\n"
        "            float h0 = a0.a + w0;\n"
        "            float h1 = a1.a + w1;\n"
        "            float ma = max(h0, h1) - depth;\n"
        "            float b0 = max(h0 - ma, 0.0);\n"
        "            float b1 = max(h1 - ma, 0.0);\n"
        "            float blend1 = b1 / max(b0 + b1, 0.0001);\n"
        "            vec3 texAlb1 = pow(a1.rgb, vec3(1.22)) * tints[i1];\n"
        "            texAlb = mix(texAlb, texAlb1, blend1);\n"
        "\n"
        "            if (normFade > 0.02 && blend1 > 0.05) {\n"
        "                float r1 = 0.85;\n"
        "                vec3 n1 = sampleTriNormalRough(i1, fragWorldPos, N0, tw, scNear, uvWarp, r1);\n"
        "                texN = normalize(mix(texN, n1, blend1));\n"
        "                texRough = mix(texRough, r1, blend1);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        albedo = mix(macroAlbedo, texAlb, texFade);\n"
        "        N = normalize(mix(N0, texN, normFade * texFade));\n"
        "        roughness = mix(0.85, texRough, texFade);\n"
        "    }\n"
        "\n"
        "    albedo *= macroShade;\n"
        "    albedo = mix(albedo, vec3(0.18, 0.27, 0.30), riverWet * 0.52);\n"
        "\n"
        "    // Arena mojada en orillas y cauces de río (más oscura y reflectante)\n"
        "    float wetZone = clamp((1.0 - smoothstep(-0.2, 1.35, altAboveSea)) + riverWet * 0.85, 0.0, 1.0);\n"
        "    albedo *= mix(1.0, 0.64, wetZone);\n"
        "    roughness = mix(roughness, 0.18, wetZone * 0.85);\n"
        "    albedo *= cavityAO;\n"
        "\n"
        "    float sunWrap = dot(radialUp, L);\n"
        "    float dayMask = smoothstep(-0.18, 0.18, sunWrap);\n"
        "    float diff = max(dot(N, L), 0.0) * dayMask;\n"
        "    float skyHemi = dot(N, radialUp) * 0.5 + 0.5;\n"
        "\n"
        "    vec3 H = normalize(L + V);\n"
        "    float specPow = mix(96.0, 8.0, clamp(roughness, 0.0, 1.0));\n"
        "    float specStrength = mix(0.42, 0.03, clamp(roughness, 0.0, 1.0));\n"
        "    float spec = pow(max(dot(N, H), 0.0), specPow) * specStrength * dayMask;\n"
        "\n"
        "    vec3 sunLight = vec3(1.35, 1.12, 0.88) * diff;\n"
        "    vec3 skyAmbient = mix(vec3(0.06, 0.09, 0.16), vec3(0.36, 0.52, 0.74), skyHemi) * (0.20 + 0.46 * dayMask);\n"
        "    vec3 lit = albedo * (sunLight + skyAmbient) + vec3(1.0, 0.93, 0.82) * spec;\n"
        "\n"
        "    // Niebla por altura en valles bajos + dispersión atmosférica lejana\n"
        "    float valleyFog = exp(-max(0.0, altAboveSea - 3.0) * 0.022);\n"
        "    float distFog = 1.0 - exp(-dist * 0.00018 * atmoDensity);\n"
        "    float fog = clamp(distFog * (0.52 + 0.72 * valleyFog), 0.0, 0.86);\n"
        "    vec3 sunGlow = vec3(0.95, 0.86, 0.74);\n"
        "    vec3 hazeCol = mix(atmoColor, sunGlow, pow(max(dot(-V, L), 0.0), 4.0) * 0.45) * (0.15 + 0.88 * smoothstep(-0.25, 0.35, sunWrap));\n"
        "    vec3 color = mix(lit, hazeCol, fog);\n"
        "\n"
        "    finalColor = vec4(aces(color), 1.0);\n"
        "}\n";

    Shader terrainShader = LoadShaderFromMemory(terrainVS, terrainFS);
    int tViewPosLoc = GetShaderLocation(terrainShader, "viewPos");
    int tSunDirLoc = GetShaderLocation(terrainShader, "sunDir");
    int tAtmoColorLoc = GetShaderLocation(terrainShader, "atmoColor");
    int tAtmoDensityLoc = GetShaderLocation(terrainShader, "atmoDensity");
    int tHasTexLoc = GetShaderLocation(terrainShader, "uHasTextures");
    int tTexAvgLoc = GetShaderLocation(terrainShader, "uTexAvgColors");
    int tAlbedoArrLoc = GetShaderLocation(terrainShader, "uAlbedoArr");
    int tNormalArrLoc = GetShaderLocation(terrainShader, "uNormalArr");

    int texQualityTab = 1; // 0: OFF, 1: 1K (1024), 2: 512px
    unsigned int albedoArrTex = 0;
    unsigned int normalArrTex = 0;
    Vector3 texAvgColors[5] = {
        { 0.26f, 0.42f, 0.20f }, // grass
        { 0.64f, 0.56f, 0.42f }, // sand
        { 0.36f, 0.34f, 0.32f }, // rock
        { 0.45f, 0.44f, 0.30f }, // steppe
        { 0.86f, 0.89f, 0.93f }  // snow
    };
    int hasTexturesFlag = LoadTerrainTextureArrays(1024, albedoArrTex, normalArrTex, texAvgColors) ? 1 : 0;

    Material matTerrain = LoadMaterialDefault();
    matTerrain.shader = terrainShader;

    const char* waterVS =
        "#version 330\n"
        "in vec3 vertexPosition;\n"
        "in vec3 vertexNormal;\n"
        "out vec3 fragWorldPos;\n"
        "out vec3 fragNormal;\n"
        "uniform mat4 mvp;\n"
        "void main() {\n"
        "    // Vértices fijos en la esfera (sin saltos LOD ni intersecciones en playas planas)\n"
        "    fragWorldPos = vertexPosition;\n"
        "    fragNormal = normalize(vertexNormal);\n"
        "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
        "}\n";

    const char* waterFS =
        "#version 330\n"
        "in vec3 fragWorldPos;\n"
        "in vec3 fragNormal;\n"
        "out vec4 finalColor;\n"
        "uniform vec3 viewPos;\n"
        "uniform vec3 sunDir;\n"
        "uniform vec3 atmoColor;\n"
        "uniform float atmoDensity;\n"
        "uniform float seconds;\n"
        "void main() {\n"
        "    vec3 N0 = normalize(fragNormal);\n"
        "    vec3 L = normalize(sunDir);\n"
        "    vec3 V = normalize(viewPos - fragWorldPos);\n"
        "    float dist = length(viewPos - fragWorldPos);\n"
        "\n"
        "    // Ondas animadas por normal en el fragmento, atenuadas con la distancia para evitar ruido lejano\n"
        "    float rippleFade = 1.0 - smoothstep(120.0, 900.0, dist);\n"
        "    vec3 ripple = vec3(\n"
        "        cos(fragWorldPos.x * 0.32 + seconds * 1.8) * 0.045 + sin(fragWorldPos.z * 0.65 - seconds * 1.3) * 0.025,\n"
        "        sin(fragWorldPos.y * 0.32 - seconds * 1.4) * 0.045,\n"
        "        cos(fragWorldPos.z * 0.32 + seconds * 1.6) * 0.045 + sin(fragWorldPos.x * 0.58 + seconds * 1.1) * 0.025\n"
        "    ) * rippleFade;\n"
        "    vec3 N = normalize(N0 + ripple - N0 * dot(ripple, N0));\n"
        "\n"
        "    float dayMask = smoothstep(-0.18, 0.22, dot(N0, L));\n"
        "    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);\n"
        "    vec3 deepWater = vec3(0.04, 0.20, 0.36) * (0.18 + 0.82 * dayMask);\n"
        "    vec3 skyReflect = atmoColor * (0.15 + 0.85 * dayMask);\n"
        "    vec3 waterCol = mix(deepWater, skyReflect, clamp(fresnel * 0.85 + 0.14, 0.0, 1.0));\n"
        "\n"
        "    vec3 H = normalize(L + V);\n"
        "    float spec = pow(max(dot(N, H), 0.0), 120.0) * 0.85 * dayMask;\n"
        "    waterCol += vec3(1.0, 0.95, 0.82) * spec;\n"
        "\n"
        "    float fog = 1.0 - exp(-dist * 0.00013 * atmoDensity);\n"
        "    waterCol = mix(waterCol, skyReflect, clamp(fog, 0.0, 0.82));\n"
        "    finalColor = vec4(waterCol, 0.84);\n"
        "}\n";

    Shader waterShader = LoadShaderFromMemory(waterVS, waterFS);
    int wSecondsLoc = GetShaderLocation(waterShader, "seconds");
    int wViewPosLoc = GetShaderLocation(waterShader, "viewPos");
    int wSunDirLoc = GetShaderLocation(waterShader, "sunDir");
    int wAtmoColorLoc = GetShaderLocation(waterShader, "atmoColor");
    int wAtmoDensityLoc = GetShaderLocation(waterShader, "atmoDensity");

    Material matWater = LoadMaterialDefault();
    matWater.shader = waterShader;

    // --- SHADER PARA VEGETACIÓN Y ROCAS INSTANCIADAS (Estilo BotW + Ráfagas de viento + Alpha Cutout) ---
    const char* instVS =
        "#version 330\n"
        "in vec3 vertexPosition;\n"
        "in vec3 vertexNormal;\n"
        "in vec2 vertexTexCoord;\n"
        "in vec4 vertexColor;\n"
        "in mat4 instanceTransform;\n"
        "out vec3 fragWorldPos;\n"
        "out vec3 fragNormal;\n"
        "out vec2 fragTexCoord;\n"
        "out vec4 fragColor;\n"
        "uniform mat4 mvp;\n"
        "uniform float seconds;\n"
        "uniform float windStrength;\n"
        "uniform int uInstMode;\n"
        "void main() {\n"
        "    vec4 wp = instanceTransform * vec4(vertexPosition, 1.0);\n"
        "    vec3 root = instanceTransform[3].xyz;\n"
        "    if (windStrength > 0.001) {\n"
        "        float gust = sin(seconds * 2.1 + dot(root, vec3(0.16, 0.07, 0.13))) * 0.65 +\n"
        "                     cos(seconds * 3.7 + dot(root, vec3(-0.11, 0.14, 0.19))) * 0.35;\n"
        "        float flutter = sin(seconds * 5.2 + wp.x * 1.4 + wp.z * 1.1) * 0.18;\n"
        "        float weight = (uInstMode == 0) ? pow(clamp(vertexColor.r, 0.0, 1.0), 1.35) : clamp(vertexPosition.y * 0.25, 0.0, 1.0);\n"
        "        vec3 tang = normalize(cross(normalize(wp.xyz), vec3(0.0, 1.0, 0.1)));\n"
        "        vec3 bitang = normalize(cross(normalize(wp.xyz), tang));\n"
        "        wp.xyz += (tang * (gust + flutter) + bitang * (gust * 0.45)) * weight * windStrength;\n"
        "    }\n"
        "    fragWorldPos = wp.xyz;\n"
        "    fragNormal = normalize(mat3(instanceTransform) * vertexNormal);\n"
        "    fragTexCoord = vertexTexCoord;\n"
        "    fragColor = vertexColor;\n"
        "    gl_Position = mvp * wp;\n"
        "}\n";

    const char* instFS =
        "#version 330\n"
        "in vec3 fragWorldPos;\n"
        "in vec3 fragNormal;\n"
        "in vec2 fragTexCoord;\n"
        "in vec4 fragColor;\n"
        "out vec4 finalColor;\n"
        "uniform sampler2D texture0;\n"
        "uniform sampler2DArray uAlbedoArr;\n"
        "uniform vec3 uGrassRootCol;\n"
        "uniform vec3 viewPos;\n"
        "uniform vec3 sunDir;\n"
        "uniform vec3 atmoColor;\n"
        "uniform float atmoDensity;\n"
        "uniform int uInstMode;\n"
        "uniform int uHasTextures;\n"
        "vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }\n"
        "void main() {\n"
        "    vec3 N = normalize(fragNormal);\n"
        "    vec3 L = normalize(sunDir);\n"
        "    vec3 V = normalize(viewPos - fragWorldPos);\n"
        "    vec3 radialUp = normalize(fragWorldPos);\n"
        "    float dist = length(viewPos - fragWorldPos);\n"
        "    float altAboveSea = length(fragWorldPos) - 10000.0;\n"
        "\n"
        "    vec3 baseAlb = fragColor.rgb;\n"
        "    float sss = 0.0;\n"
        "    if (uInstMode == 0) {\n"
        "        // Hierba estilo BotW: raíz integrada al tono del suelo, puntas verde-dorado vibrante\n"
        "        float hT = fragColor.r;\n"
        "        float bVar = fragColor.g;\n"
        "        float ao = mix(0.60, 1.08, hT);\n"
        "        vec3 tipCol = mix(vec3(0.30, 0.56, 0.18), vec3(0.56, 0.78, 0.24), bVar * 0.85);\n"
        "        baseAlb = mix(uGrassRootCol * vec3(0.95, 1.08, 0.86), tipCol, smoothstep(0.08, 0.92, hT)) * ao;\n"
        "        sss = pow(max(dot(-V, L), 0.0), 3.0) * hT * 0.55;\n"
        "    } else if (uInstMode == 1) {\n"
        "        vec4 texel = texture(texture0, fragTexCoord);\n"
        "        if (texel.a < 0.36) discard;\n"
        "        baseAlb = pow(texel.rgb, vec3(1.18)) * fragColor.r;\n"
        "        sss = pow(max(dot(-V, L), 0.0), 3.0) * 0.42;\n"
        "    } else if (uInstMode == 2) {\n"
        "        if (uHasTextures == 1) {\n"
        "            vec3 tw = pow(abs(N), vec3(4.0)); tw /= max(tw.x + tw.y + tw.z, 0.0001);\n"
        "            vec3 rCol = texture(uAlbedoArr, vec3(fragWorldPos.zy * 0.18, 2.0)).rgb * tw.x +\n"
        "                        texture(uAlbedoArr, vec3(fragWorldPos.xz * 0.18, 2.0)).rgb * tw.y +\n"
        "                        texture(uAlbedoArr, vec3(fragWorldPos.xy * 0.18, 2.0)).rgb * tw.z;\n"
        "            baseAlb = pow(rCol, vec3(1.22)) * vec3(0.76, 0.78, 0.82) * fragColor.r;\n"
        "            // Musgo sutil en la cara superior de las rocas\n"
        "            float moss = smoothstep(0.62, 0.92, dot(N, radialUp));\n"
        "            baseAlb = mix(baseAlb, vec3(0.24, 0.38, 0.18), moss * 0.35);\n"
        "        } else {\n"
        "            baseAlb = vec3(0.32, 0.32, 0.31) * fragColor.r;\n"
        "        }\n"
        "    } else if (uInstMode == 3) {\n"
        "        vec3 bark = texture(texture0, fragTexCoord).rgb;\n"
        "        baseAlb = pow(bark, vec3(1.20)) * fragColor.r;\n"
        "    }\n"
        "\n"
        "    float sunWrap = dot(radialUp, L);\n"
        "    float dayMask = smoothstep(-0.18, 0.18, sunWrap);\n"
        "    float wrapDiff = (uInstMode <= 1) ? clamp((dot(N, L) + 0.38) / 1.38, 0.0, 1.0) : max(dot(N, L), 0.0);\n"
        "    float diff = wrapDiff * dayMask;\n"
        "    float skyHemi = dot(N, radialUp) * 0.5 + 0.5;\n"
        "    vec3 sunLight = vec3(1.36, 1.14, 0.88) * diff + vec3(1.15, 1.18, 0.55) * (sss * dayMask);\n"
        "    vec3 skyAmbient = mix(vec3(0.08, 0.14, 0.22), vec3(0.38, 0.56, 0.78), skyHemi) * (0.24 + 0.48 * dayMask);\n"
        "    vec3 lit = baseAlb * (sunLight + skyAmbient);\n"
        "\n"
        "    float valleyFog = exp(-max(0.0, altAboveSea - 3.0) * 0.022);\n"
        "    float distFog = 1.0 - exp(-dist * 0.00018 * atmoDensity);\n"
        "    float fog = clamp(distFog * (0.52 + 0.72 * valleyFog), 0.0, 0.86);\n"
        "    vec3 sunGlow = vec3(0.95, 0.86, 0.74);\n"
        "    vec3 hazeCol = mix(atmoColor, sunGlow, pow(max(dot(-V, L), 0.0), 4.0) * 0.45) * (0.15 + 0.88 * smoothstep(-0.25, 0.35, sunWrap));\n"
        "    vec3 col = mix(lit, hazeCol, fog);\n"
        "    finalColor = vec4(aces(col), 1.0);\n"
        "}\n";

    Shader instShader = LoadShaderFromMemory(instVS, instFS);
    instShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(instShader, "mvp");
    instShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocationAttrib(instShader, "instanceTransform");
    int iSecondsLoc = GetShaderLocation(instShader, "seconds");
    int iWindLoc = GetShaderLocation(instShader, "windStrength");
    int iViewPosLoc = GetShaderLocation(instShader, "viewPos");
    int iSunDirLoc = GetShaderLocation(instShader, "sunDir");
    int iAtmoColorLoc = GetShaderLocation(instShader, "atmoColor");
    int iAtmoDensityLoc = GetShaderLocation(instShader, "atmoDensity");
    int iInstModeLoc = GetShaderLocation(instShader, "uInstMode");
    int iHasTexLoc = GetShaderLocation(instShader, "uHasTextures");
    int iAlbedoArrLoc = GetShaderLocation(instShader, "uAlbedoArr");
    int iGrassRootLoc = GetShaderLocation(instShader, "uGrassRootCol");

    Material matInstanced = LoadMaterialDefault();
    matInstanced.shader = instShader;

    Texture2D foliageAtlasTex = { 0 };
    if (FileExists("assets/textures_src/foliage_atlas.png")) {
        foliageAtlasTex = LoadTexture("assets/textures_src/foliage_atlas.png");
        GenTextureMipmaps(&foliageAtlasTex);
        SetTextureFilter(foliageAtlasTex, TEXTURE_FILTER_TRILINEAR);
        SetTextureWrap(foliageAtlasTex, TEXTURE_WRAP_CLAMP);
    }
    auto loadBarkTex = [](const char* path) -> Texture2D {
        if (!FileExists(path)) return Texture2D{ 0 };
        Image img = LoadImage(path);
        if (!img.data) return Texture2D{ 0 };
        ImageResize(&img, 512, 512);
        Texture2D tex = LoadTextureFromImage(img);
        UnloadImage(img);
        GenTextureMipmaps(&tex);
        SetTextureFilter(tex, TEXTURE_FILTER_TRILINEAR);
        SetTextureWrap(tex, TEXTURE_WRAP_REPEAT);
        return tex;
    };
    Texture2D barkOakTex = loadBarkTex("assets/textures_src/bark_oak/Diffuse.jpg");
    Texture2D barkPineTex = loadBarkTex("assets/textures_src/bark_pine/Diffuse.jpg");

    Mesh grassMesh = BuildGrassTuftMesh();
    Mesh flowerMesh = BuildFlowerTuftMesh();
    Mesh reedMesh = BuildReedMesh();
    Mesh bushMesh = BuildBushMesh();
    Mesh rockMesh = BuildRockMesh();
    Mesh oakTrunkMesh = BuildOakTrunkMesh();
    Mesh oakCanopyMesh = BuildOakCanopyMesh();
    Mesh pineTrunkMesh = BuildPineTrunkMesh();
    Mesh pineCanopyMesh = BuildPineCanopyMesh();

    // --- DOMO DE CIELO Y NUBES PROCEDURALES ---
    const char* skyVS =
        "#version 330\n"
        "in vec3 vertexPosition;\n"
        "out vec3 fragDir;\n"
        "uniform mat4 mvp;\n"
        "void main() {\n"
        "    fragDir = normalize(vertexPosition);\n"
        "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
        "}\n";

    const char* skyFS =
        "#version 330\n"
        "in vec3 fragDir;\n"
        "out vec4 finalColor;\n"
        "uniform vec3 sunDir;\n"
        "uniform vec3 camUp;\n"
        "uniform float spaceFactor;\n"
        "uniform float seconds;\n"
        "float hash21(vec2 p) {\n"
        "    p = fract(p * vec2(123.34, 456.21));\n"
        "    p += dot(p, p + 45.32);\n"
        "    return fract(p.x * p.y);\n"
        "}\n"
        "float valueNoise2D(vec2 p) {\n"
        "    vec2 i = floor(p); vec2 f = fract(p);\n"
        "    f = f * f * (3.0 - 2.0 * f);\n"
        "    return mix(mix(hash21(i), hash21(i + vec2(1,0)), f.x),\n"
        "               mix(hash21(i + vec2(0,1)), hash21(i + vec2(1,1)), f.x), f.y);\n"
        "}\n"
        "float fbmClouds(vec2 p) {\n"
        "    float v = 0.0, a = 0.5;\n"
        "    for (int i = 0; i < 4; ++i) { v += a * valueNoise2D(p); p *= 2.07; a *= 0.5; }\n"
        "    return v;\n"
        "}\n"
        "vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }\n"
        "void main() {\n"
        "    vec3 d = normalize(fragDir);\n"
        "    vec3 L = normalize(sunDir);\n"
        "    float elev = dot(d, camUp);\n"
        "    float dayAmt = smoothstep(-0.20, 0.30, dot(camUp, L));\n"
        "    vec3 zenithCol = mix(vec3(0.03, 0.05, 0.10), vec3(0.20, 0.44, 0.80), dayAmt);\n"
        "    vec3 horizCol  = mix(vec3(0.08, 0.11, 0.18), vec3(0.68, 0.80, 0.92), dayAmt);\n"
        "    vec3 sky = mix(horizCol, zenithCol, pow(clamp(elev, 0.0, 1.0), 0.65));\n"
        "\n"
        "    // Resplandor solar\n"
        "    float sunDot = max(dot(d, L), 0.0);\n"
        "    sky += vec3(1.0, 0.82, 0.58) * pow(sunDot, 12.0) * 0.45 * dayAmt;\n"
        "    sky += vec3(1.4, 1.2, 0.95) * smoothstep(0.997, 0.9995, sunDot) * dayAmt;\n"
        "\n"
        "    // Nubes FBM suaves en el hemisferio superior\n"
        "    if (elev > 0.02 && spaceFactor < 0.95) {\n"
        "        vec3 east = normalize(cross(vec3(0.0, 1.0, 0.01), camUp));\n"
        "        vec3 north = normalize(cross(camUp, east));\n"
        "        vec2 uv = vec2(dot(d, east), dot(d, north)) / (elev + 0.14);\n"
        "        float c = fbmClouds(uv * 1.15 + vec2(seconds * 0.012, seconds * 0.006));\n"
        "        float cloudMask = smoothstep(0.48, 0.72, c) * smoothstep(0.02, 0.18, elev) * (1.0 - spaceFactor);\n"
        "        vec3 cloudCol = mix(vec3(0.75, 0.80, 0.88), vec3(1.18, 1.06, 0.94), pow(sunDot, 2.0)) * (0.25 + 0.75 * dayAmt);\n"
        "        sky = mix(sky, cloudCol, cloudMask * 0.88);\n"
        "    }\n"
        "\n"
        "    vec3 spaceCol = vec3(0.015, 0.02, 0.04);\n"
        "    vec3 finalSky = mix(sky, spaceCol, spaceFactor);\n"
        "    finalColor = vec4(aces(finalSky), 1.0);\n"
        "}\n";

    Shader skyShader = LoadShaderFromMemory(skyVS, skyFS);
    int sSunDirLoc = GetShaderLocation(skyShader, "sunDir");
    int sCamUpLoc = GetShaderLocation(skyShader, "camUp");
    int sSpaceLoc = GetShaderLocation(skyShader, "spaceFactor");
    int sSecondsLoc = GetShaderLocation(skyShader, "seconds");

    Mesh skyMesh = GenMeshSphere(250.0f, 24, 16);
    Model skyModel = LoadModelFromMesh(skyMesh);
    skyModel.materials[0].shader = skyShader;

    const char* atmoVS =
        "#version 330\n"
        "in vec3 vertexPosition;\n"
        "in vec3 vertexNormal;\n"
        "out vec3 fragWorldPos;\n"
        "out vec3 fragNormal;\n"
        "uniform mat4 mvp;\n"
        "uniform mat4 matModel;\n"
        "void main() {\n"
        "    vec4 wp = matModel * vec4(vertexPosition, 1.0);\n"
        "    fragWorldPos = wp.xyz;\n"
        "    fragNormal = normalize(mat3(matModel) * vertexNormal);\n"
        "    gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
        "}\n";

    const char* atmoFS =
        "#version 330\n"
        "in vec3 fragWorldPos;\n"
        "in vec3 fragNormal;\n"
        "out vec4 finalColor;\n"
        "uniform vec3 viewPos;\n"
        "uniform vec3 sunDir;\n"
        "uniform vec3 atmoColor;\n"
        "void main() {\n"
        "    vec3 N = normalize(fragNormal);\n"
        "    vec3 V = normalize(viewPos - fragWorldPos);\n"
        "    vec3 L = normalize(sunDir);\n"
        "    float rim = pow(clamp(1.0 - abs(dot(N, V)), 0.0, 1.0), 3.0);\n"
        "    float daySide = smoothstep(-0.25, 0.45, dot(N, L));\n"
        "    float alpha = rim * (0.10 + 0.52 * daySide);\n"
        "    finalColor = vec4(atmoColor, alpha);\n"
        "}\n";

    Shader atmoShader = LoadShaderFromMemory(atmoVS, atmoFS);
    int aViewPosLoc = GetShaderLocation(atmoShader, "viewPos");
    int aSunDirLoc = GetShaderLocation(atmoShader, "sunDir");
    int aAtmoColorLoc = GetShaderLocation(atmoShader, "atmoColor");

    Mesh atmoMesh = GenMeshSphere(Terrain::PLANET_RADIUS + 1400.0f, 48, 32);
    Model atmoModel = LoadModelFromMesh(atmoMesh);
    atmoModel.materials[0].shader = atmoShader;

    // Sol cálido rasante (resalta colinas, praderas y sombras del relieve)
    Vector3 sunDir = Vector3Normalize(Vector3{ 0.78f, 0.28f, 0.52f });
    Vector3 atmoColor = { 0.52f, 0.74f, 0.92f };

    Vector3 spawnDir = planeta.findScenicSpawnDirection();
    PlanetHit spawnHit = planeta.sampleAtDirection(spawnDir);
    float spawnRadius = std::max(spawnHit.terrainRadius, spawnHit.waterRadius);

    Vector3 playerPos = Vector3Scale(spawnDir, spawnRadius);
    Vector3 initRef = (std::abs(spawnDir.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
    Vector3 camForward = Vector3Normalize(Vector3CrossProduct(initRef, spawnDir));
    Vector3 avatarForward = camForward;

    Camera3D camera = { 0 };
    camera.up = spawnDir;
    float cameraPitch = -0.22f;
    camera.position = Vector3Add(Vector3Scale(spawnDir, spawnRadius + 3.0f), Vector3Scale(camForward, -5.2f));
    camera.target = Vector3Scale(spawnDir, spawnRadius + 1.4f);
    camera.fovy = 58.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    PhysicsBall ball = { { 0, 0, 0 }, { 0, 0, 0 }, 1.2f, false, { 0, 0 }, { 0, 0, 0 } };

    bool panelPerfExpanded = true;
    bool panelMenuExpanded = true;
    bool cameraGravity = true;  // Inicia en Modo Aventura 3ª Persona (1.8 m)
    bool thirdPerson = true;    // Tecla C alterna 3ª / 1ª persona
    bool isGrounded = true;
    bool isGliding = false;
    float verticalVel = 0.0f;
    Vector3 horizontalVel = { 0.0f, 0.0f, 0.0f };
    float bobPhase = 0.0f;
    float bobWeight = 0.0f;
    float strafeTilt = 0.0f;

    PropInstanceLists cachedProps;
    PropInstanceLists visibleProps;
    Vector3 lastPropFocus = { 0, 0, 0 };
    bool propsValid = false;

    Rectangle perfBtn = { 1040.0f, 20.0f, 220.0f, 30.0f };
    Rectangle menuBtn = { 20.0f, 20.0f, 280.0f, 30.0f };

    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        if (dt > 0.05f) dt = 0.05f;

        if (IsKeyPressed(KEY_TAB)) {
            if (IsCursorHidden()) EnableCursor();
            else DisableCursor();
        }

        if (IsKeyPressed(KEY_M)) {
            mapMode = (mapMode + 1) % 3;
        }

        if (IsKeyPressed(KEY_C)) {
            thirdPerson = !thirdPerson;
        }

        if (IsKeyPressed(KEY_R)) {
            Vector3 refPos = cameraGravity ? playerPos : camera.position;
            Vector3 dir = Vector3Normalize(refPos);
            PlanetHit hit = planeta.sampleAtDirection(dir);
            ball.position = Vector3Scale(dir, hit.terrainRadius + ball.radius);
            ball.velocity = Vector3{ 0, 0, 0 };
            ball.active = true;
        }

        if (IsKeyPressed(KEY_G)) {
            cameraGravity = !cameraGravity;
            verticalVel = 0.0f;
            isGliding = false;
            horizontalVel = Vector3{ 0.0f, 0.0f, 0.0f };
            if (cameraGravity) {
                Vector3 curUp = Vector3Normalize(camera.position);
                float curSurf = planeta.getRadiusAt(curUp);
                float curR = Vector3Length(camera.position);
                float feetR = (curR <= curSurf + 4.5f) ? curSurf : (curR - 1.8f);
                playerPos = Vector3Scale(curUp, feetR);
                isGrounded = (feetR <= curSurf + 0.35f);
                avatarForward = camForward;
            }
        }

        if (IsKeyPressed(KEY_O)) {
            cameraGravity = false;
            isGliding = false;
            isGrounded = false;
            verticalVel = 0.0f;
            horizontalVel = Vector3{ 0.0f, 0.0f, 0.0f };
            Vector3 dir = Vector3Normalize(camera.position);
            camera.position = Vector3Scale(dir, Terrain::PLANET_RADIUS + 16500.0f);
            cameraPitch = -1.25f;
        }

        Vector3 activePos = cameraGravity ? playerPos : camera.position;
        Vector3 camUp = Vector3Normalize(activePos);
        camForward = Vector3Subtract(camForward, Vector3Scale(camUp, Vector3DotProduct(camForward, camUp)));
        if (Vector3Length(camForward) < 0.001f) {
            Vector3 fallback = (std::abs(camUp.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
            camForward = Vector3CrossProduct(fallback, camUp);
        }
        camForward = Vector3Normalize(camForward);
        Vector3 camRight = Vector3Normalize(Vector3CrossProduct(camForward, camUp));

        PlanetHit camHit = planeta.sampleAtDirection(camUp);
        float camRadius = Vector3Length(activePos);
        float altAboveTerrain = camRadius - camHit.terrainRadius;
        bool isUnderwater = renderWater && camHit.hasWater && (camRadius + (cameraGravity ? 1.3f : 0.0f) < camHit.waterRadius);

        float targetFov = 58.0f;

        if (IsCursorHidden()) {
            static int mouseWarmupFrames = 0;
            Vector2 mouseDelta = (mouseWarmupFrames++ < 2) ? Vector2{ 0.0f, 0.0f } : GetMouseDelta();
            float sensitivity = 0.0018f;

            float yawDelta = -mouseDelta.x * sensitivity;
            camForward = Vector3Normalize(Vector3Add(
                Vector3Scale(camForward, cosf(yawDelta)),
                Vector3Scale(camRight, -sinf(yawDelta))
            ));
            camRight = Vector3Normalize(Vector3CrossProduct(camForward, camUp));

            cameraPitch -= mouseDelta.y * sensitivity;
            float maxPitch = 88.0f * (3.14159265f / 180.0f);
            if (cameraPitch > maxPitch) cameraPitch = maxPitch;
            if (cameraPitch < -maxPitch) cameraPitch = -maxPitch;

            Vector3 moveDir = { 0, 0, 0 };
            if (IsKeyDown(KEY_W)) moveDir = Vector3Add(moveDir, camForward);
            if (IsKeyDown(KEY_S)) moveDir = Vector3Subtract(moveDir, camForward);
            if (IsKeyDown(KEY_D)) moveDir = Vector3Add(moveDir, camRight);
            if (IsKeyDown(KEY_A)) moveDir = Vector3Subtract(moveDir, camRight);

            bool hasMoveInput = Vector3Length(moveDir) > 0.0f;
            if (hasMoveInput) moveDir = Vector3Normalize(moveDir);
            bool sprinting = IsKeyDown(KEY_LEFT_CONTROL);

            if (cameraGravity) {
                float targetSpeed = 7.5f;
                if (isUnderwater) {
                    targetSpeed = sprinting ? 9.5f : 5.5f;
                    isGliding = false;
                } else if (isGliding) {
                    targetSpeed = sprinting ? 26.0f : 18.5f;
                    targetFov = sprinting ? 70.0f : 64.0f;
                } else {
                    targetSpeed = sprinting ? 14.0f : 7.5f;
                    if (sprinting && hasMoveInput) targetFov = 67.0f;
                }
                targetSpeed *= uiSpeedMult;

                horizontalVel = Vector3Subtract(horizontalVel, Vector3Scale(camUp, Vector3DotProduct(horizontalVel, camUp)));
                Vector3 desiredVel = Vector3Scale(moveDir, targetSpeed);
                float accel = isGrounded ? 18.0f : (isGliding ? 5.0f : 8.5f);
                float blend = std::min(1.0f, accel * dt);
                horizontalVel = Vector3Add(horizontalVel, Vector3Scale(Vector3Subtract(desiredVel, horizontalVel), blend));

                if (hasMoveInput) {
                    avatarForward = Vector3Normalize(Vector3Add(
                        avatarForward,
                        Vector3Scale(Vector3Subtract(moveDir, avatarForward), std::min(1.0f, 12.0f * dt))
                    ));
                }

                if (isUnderwater) {
                    isGrounded = false;
                    float swimY = 0.35f;
                    if (IsKeyDown(KEY_SPACE)) swimY = 6.5f;
                    if (IsKeyDown(KEY_LEFT_SHIFT)) swimY = -6.5f;
                    verticalVel = verticalVel + (swimY - verticalVel) * std::min(1.0f, 8.0f * dt);
                } else if (isGrounded) {
                    isGliding = false;
                    verticalVel = 0.0f;
                    if (IsKeyPressed(KEY_SPACE)) {
                        verticalVel = 8.4f;
                        isGrounded = false;
                    }
                } else {
                    if (IsKeyPressed(KEY_SPACE)) {
                        isGliding = !isGliding;
                    }
                    float gravAccel = (verticalVel > 0.0f) ? (uiGravity * 3.1f) : (uiGravity * 4.3f);
                    verticalVel -= gravAccel * dt;
                    if (isGliding && verticalVel < -2.6f) {
                        verticalVel = verticalVel + (-2.6f - verticalVel) * std::min(1.0f, 10.0f * dt);
                    }
                }

                Vector3 totalStep = Vector3Add(horizontalVel, Vector3Scale(camUp, verticalVel));
                playerPos = Vector3Add(playerPos, Vector3Scale(totalStep, dt));
            } else {
                float altBonus = std::max(0.0f, altAboveTerrain - 40.0f) * 0.40f;
                float baseSpeed = (isUnderwater ? 12.0f : (55.0f + altBonus)) * uiSpeedMult;
                if (baseSpeed > 2200.0f) baseSpeed = 2200.0f;
                float speed = sprinting ? baseSpeed * 3.0f : baseSpeed;
                if (sprinting && hasMoveInput) targetFov = 70.0f;

                if (IsKeyDown(KEY_SPACE)) moveDir = Vector3Add(moveDir, camUp);
                if (IsKeyDown(KEY_LEFT_SHIFT)) moveDir = Vector3Subtract(moveDir, camUp);

                if (Vector3Length(moveDir) > 0.0f) {
                    moveDir = Vector3Normalize(moveDir);
                    camera.position = Vector3Add(camera.position, Vector3Scale(moveDir, speed * dt));
                }
            }
        } else if (cameraGravity) {
            verticalVel = 0.0f;
            isGliding = false;
        }

        camera.fovy = camera.fovy + (targetFov - camera.fovy) * std::min(1.0f, 7.5f * dt);

        if (cameraGravity) {
            camUp = Vector3Normalize(playerPos);
            float surfaceR = planeta.getRadiusAt(camUp);
            float feetR = Vector3Length(playerPos);
            if (feetR <= surfaceR) {
                playerPos = Vector3Scale(camUp, surfaceR);
                if (verticalVel <= 0.0f) {
                    verticalVel = 0.0f;
                    isGrounded = true;
                    isGliding = false;
                }
            } else if (isGrounded && feetR <= surfaceR + 0.65f && verticalVel <= 0.0f) {
                playerPos = Vector3Scale(camUp, surfaceR);
            } else {
                isGrounded = false;
            }

            camForward = Vector3Normalize(Vector3Subtract(camForward, Vector3Scale(camUp, Vector3DotProduct(camForward, camUp))));
            avatarForward = Vector3Normalize(Vector3Subtract(avatarForward, Vector3Scale(camUp, Vector3DotProduct(avatarForward, camUp))));
            Vector3 lookDir = Vector3Normalize(Vector3Add(
                Vector3Scale(camForward, cosf(cameraPitch)),
                Vector3Scale(camUp, sinf(cameraPitch))
            ));

            if (thirdPerson) {
                Vector3 pivot = Vector3Add(playerPos, Vector3Scale(camUp, 1.45f));
                float camDist = isGliding ? 6.2f : 5.0f;
                Vector3 desiredCam = Vector3Subtract(pivot, Vector3Scale(lookDir, camDist));
                Vector3 dcUp = Vector3Normalize(desiredCam);
                float dcTerrainR = planeta.getRadiusAt(dcUp);
                if (Vector3Length(desiredCam) < dcTerrainR + 0.65f) {
                    desiredCam = Vector3Scale(dcUp, dcTerrainR + 0.65f);
                }
                camera.position = desiredCam;
                camera.target = Vector3Add(pivot, Vector3Scale(camForward, 1.2f));
            } else {
                camera.position = Vector3Add(playerPos, Vector3Scale(camUp, 1.70f));
                camera.target = Vector3Add(camera.position, lookDir);
            }
            camera.up = camUp;
        } else {
            camUp = Vector3Normalize(camera.position);
            float surfaceR = planeta.getRadiusAt(camUp);
            if (Vector3Length(camera.position) < surfaceR + 2.0f) {
                camera.position = Vector3Scale(camUp, surfaceR + 2.0f);
            }
            camForward = Vector3Normalize(Vector3Subtract(camForward, Vector3Scale(camUp, Vector3DotProduct(camForward, camUp))));
            Vector3 lookDir = Vector3Normalize(Vector3Add(
                Vector3Scale(camForward, cosf(cameraPitch)),
                Vector3Scale(camUp, sinf(cameraPitch))
            ));
            camera.up = camUp;
            camera.target = Vector3Add(camera.position, lookDir);
        }

        camHit = planeta.sampleAtDirection(camUp);
        camRadius = Vector3Length(cameraGravity ? playerPos : camera.position);
        altAboveTerrain = camRadius - camHit.terrainRadius;
        isUnderwater = renderWater && camHit.hasWater && (Vector3Length(camera.position) < camHit.waterRadius);

        // Planos near/far escalados con la altitud para maximizar precisión del depth buffer (sin Z-fighting)
        float farPlaneDist = 14000.0f;
        if (altAboveTerrain < 15.0f) {
            farPlaneDist = 14000.0f;
            rlSetClipPlanes(0.25, farPlaneDist);
        } else if (altAboveTerrain < 150.0f) {
            farPlaneDist = 22000.0f;
            rlSetClipPlanes(1.5, farPlaneDist);
        } else if (altAboveTerrain < 800.0f) {
            farPlaneDist = 30000.0f;
            rlSetClipPlanes(8.0, farPlaneDist);
        } else {
            farPlaneDist = 65000.0f;
            rlSetClipPlanes(35.0, farPlaneDist);
        }

        camForward = Vector3Normalize(Vector3Subtract(camForward, Vector3Scale(camUp, Vector3DotProduct(camForward, camUp))));
        Vector3 lookDir = Vector3Normalize(Vector3Add(
            Vector3Scale(camForward, cosf(cameraPitch)),
            Vector3Scale(camUp, sinf(cameraPitch))
        ));
        camera.up = camUp;
        camera.target = Vector3Add(camera.position, lookDir);

        planeta.update(camera.position);

        if (ball.active) {
            Vector3 bUp = Vector3Normalize(ball.position);
            Vector3 ref = (std::abs(bUp.y) < 0.9f) ? Vector3{ 0, 1, 0 } : Vector3{ 1, 0, 0 };
            Vector3 bEast = Vector3Normalize(Vector3CrossProduct(ref, bUp));
            Vector3 bNorth = Vector3Normalize(Vector3CrossProduct(bUp, bEast));

            ball.currentGrad = planeta.calculateTangentGradient(bUp, bEast, bNorth);
            PlanetHit bHit = planeta.sampleAtDirection(bUp);
            bool ballUnderwater = renderWater && bHit.hasWater && (Vector3Length(ball.position) <= bHit.waterRadius + ball.radius);

            float effG = ballUnderwater ? uiGravity * 0.25f : uiGravity;
            float effFric = ballUnderwater ? uiFriction * 3.5f : uiFriction;

            ball.velocity = Vector3Subtract(ball.velocity, Vector3Scale(bUp, Vector3DotProduct(ball.velocity, bUp)));

            Vector3 slopeForce = Vector3Add(
                Vector3Scale(bEast, -effG * ball.currentGrad.x),
                Vector3Scale(bNorth, -effG * ball.currentGrad.y)
            );
            ball.tangentForceDir = Vector3Add(
                Vector3Scale(bEast, -ball.currentGrad.x),
                Vector3Scale(bNorth, -ball.currentGrad.y)
            );

            Vector3 accel = Vector3Subtract(slopeForce, Vector3Scale(ball.velocity, effFric));
            ball.velocity = Vector3Add(ball.velocity, Vector3Scale(accel, dt));
            ball.position = Vector3Add(ball.position, Vector3Scale(ball.velocity, dt));

            Vector3 newUp = Vector3Normalize(ball.position);
            float newR = planeta.getRadiusAt(newUp);
            ball.position = Vector3Scale(newUp, newR + ball.radius);
        }

        Vector2 mousePos = GetMousePosition();
        if (!IsCursorHidden() && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
            if (CheckCollisionPointRec(mousePos, perfBtn)) panelPerfExpanded = !panelPerfExpanded;
            if (CheckCollisionPointRec(mousePos, menuBtn)) panelMenuExpanded = !panelMenuExpanded;
        }

        float seconds = static_cast<float>(GetTime());
        float spaceFactor = (altAboveTerrain - 500.0f) / 3500.0f;
        if (spaceFactor < 0.0f) spaceFactor = 0.0f;
        if (spaceFactor > 1.0f) spaceFactor = 1.0f;

        float dayAtCam = std::max(0.0f, Vector3DotProduct(camUp, sunDir) * 0.5f + 0.5f);
        float atmoDensity = (1.0f - spaceFactor * 0.85f);

        Color skyColor = Color{
            static_cast<unsigned char>((118.0f * dayAtCam + 12.0f) * (1.0f - spaceFactor) + 5.0f * spaceFactor),
            static_cast<unsigned char>((175.0f * dayAtCam + 16.0f) * (1.0f - spaceFactor) + 7.0f * spaceFactor),
            static_cast<unsigned char>((230.0f * dayAtCam + 28.0f) * (1.0f - spaceFactor) + 14.0f * spaceFactor),
            255
        };

        SetShaderValue(terrainShader, tViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(terrainShader, tSunDirLoc, &sunDir, SHADER_UNIFORM_VEC3);
        SetShaderValue(terrainShader, tAtmoColorLoc, &atmoColor, SHADER_UNIFORM_VEC3);
        SetShaderValue(terrainShader, tAtmoDensityLoc, &atmoDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(terrainShader, tHasTexLoc, &hasTexturesFlag, SHADER_UNIFORM_INT);
        SetShaderValueV(terrainShader, tTexAvgLoc, texAvgColors, SHADER_UNIFORM_VEC3, 5);

        if (renderWater) {
            SetShaderValue(waterShader, wSecondsLoc, &seconds, SHADER_UNIFORM_FLOAT);
            SetShaderValue(waterShader, wViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
            SetShaderValue(waterShader, wSunDirLoc, &sunDir, SHADER_UNIFORM_VEC3);
            SetShaderValue(waterShader, wAtmoColorLoc, &atmoColor, SHADER_UNIFORM_VEC3);
            SetShaderValue(waterShader, wAtmoDensityLoc, &atmoDensity, SHADER_UNIFORM_FLOAT);
        }

        SetShaderValue(atmoShader, aViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(atmoShader, aSunDirLoc, &sunDir, SHADER_UNIFORM_VEC3);
        SetShaderValue(atmoShader, aAtmoColorLoc, &atmoColor, SHADER_UNIFORM_VEC3);

        SetShaderValue(skyShader, sSunDirLoc, &sunDir, SHADER_UNIFORM_VEC3);
        SetShaderValue(skyShader, sCamUpLoc, &camUp, SHADER_UNIFORM_VEC3);
        SetShaderValue(skyShader, sSpaceLoc, &spaceFactor, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skyShader, sSecondsLoc, &seconds, SHADER_UNIFORM_FLOAT);

        SetShaderValue(instShader, iSecondsLoc, &seconds, SHADER_UNIFORM_FLOAT);
        SetShaderValue(instShader, iViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(instShader, iSunDirLoc, &sunDir, SHADER_UNIFORM_VEC3);
        SetShaderValue(instShader, iAtmoColorLoc, &atmoColor, SHADER_UNIFORM_VEC3);
        SetShaderValue(instShader, iAtmoDensityLoc, &atmoDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(instShader, iHasTexLoc, &hasTexturesFlag, SHADER_UNIFORM_INT);
        SetShaderValue(instShader, iGrassRootLoc, &texAvgColors[0], SHADER_UNIFORM_VEC3);

        // Actualizar vegetación y rocas instanciadas solo al moverse > 10 m o en vuelo bajo
        Vector3 propFocus = cameraGravity ? playerPos : camera.position;
        if (renderProps && altAboveTerrain < 550.0f) {
            if (!propsValid || Vector3Distance(lastPropFocus, propFocus) > 10.0f) {
                planeta.gatherNearbyProps(propFocus, cachedProps);
                lastPropFocus = propFocus;
                propsValid = true;
            }
        }

        // Actualizar fase de tambaleo de cámara con cadencia real de pisadas (~2.8-3.6 pasos/s)
        float horizSpeed = Vector3Length(horizontalVel);
        bool shouldBob = cameraGravity && isGrounded && !isUnderwater && IsCursorHidden() && (horizSpeed > 0.6f);
        float targetBobWeight = shouldBob ? std::min(1.0f, horizSpeed / 7.5f) : 0.0f;
        bobWeight = bobWeight + (targetBobWeight - bobWeight) * std::min(1.0f, 14.0f * dt);
        if (shouldBob) {
            float stepFreq = 13.5f + std::min(horizSpeed, 22.0f) * 0.60f;
            bobPhase += dt * stepFreq;
        }
        float targetStrafe = (IsCursorHidden() && cameraGravity)
            ? ((IsKeyDown(KEY_D) ? 1.0f : 0.0f) - (IsKeyDown(KEY_A) ? 1.0f : 0.0f)) * 0.014f
            : 0.0f;
        strafeTilt = strafeTilt + (targetStrafe - strafeTilt) * std::min(1.0f, 10.0f * dt);

        Camera3D renderCam = camera;
        if ((!cameraGravity || !thirdPerson) && (bobWeight > 0.001f || std::abs(strafeTilt) > 0.0005f)) {
            Vector3 bobRight = Vector3Normalize(Vector3CrossProduct(camForward, camUp));
            float bobV = sinf(bobPhase) * 0.055f * bobWeight;
            float bobH = cosf(bobPhase * 0.5f) * 0.028f * bobWeight;
            Vector3 bobOffset = Vector3Add(Vector3Scale(camUp, bobV), Vector3Scale(bobRight, bobH));
            renderCam.position = Vector3Add(camera.position, bobOffset);
            renderCam.target = Vector3Add(camera.target, bobOffset);
            float rollAngle = cosf(bobPhase * 0.5f) * 0.008f * bobWeight + strafeTilt;
            renderCam.up = Vector3Normalize(Vector3Add(camUp, Vector3Scale(bobRight, rollAngle)));
        }

        CameraFrustum frustum = Terrain::buildFrustum(renderCam, static_cast<float>(screenWidth) / static_cast<float>(screenHeight), farPlaneDist);

        BeginDrawing();
            ClearBackground(isUnderwater ? Color{ 15, 58, 102, 255 } : skyColor);

            BeginMode3D(renderCam);
                // Domo de cielo + nubes procedurales detrás de todo
                if (!isUnderwater) {
                    rlDisableDepthTest();
                    rlDisableDepthMask();
                    rlSetCullFace(RL_CULL_FACE_FRONT);
                    DrawModel(skyModel, renderCam.position, 1.0f, WHITE);
                    rlSetCullFace(RL_CULL_FACE_BACK);
                    rlEnableDepthMask();
                    rlEnableDepthTest();
                }

                if (hasTexturesFlag) {
                    BindTexture2DArray(terrainShader.id, tAlbedoArrLoc, 1, albedoArrTex);
                    BindTexture2DArray(terrainShader.id, tNormalArrLoc, 2, normalArrTex);
                }
                planeta.drawTerrain(matTerrain, frustum);

                // Vegetación y rocas instanciadas con frustum culling (estilo BotW + Leaf Cards)
                if (renderProps && propsValid && altAboveTerrain < 550.0f) {
                    FilterPropsByFrustum(cachedProps, frustum, visibleProps);
                    float zeroWind = 0.0f;
                    float grassWind = 0.22f;
                    float treeWind = 0.055f;
                    int modeGrass = 0, modeAtlas = 1, modeRock = 2, modeBark = 3;

                    if (!visibleProps.rocks.empty()) {
                        if (hasTexturesFlag) BindTexture2DArray(instShader.id, iAlbedoArrLoc, 1, albedoArrTex);
                        SetShaderValue(instShader, iWindLoc, &zeroWind, SHADER_UNIFORM_FLOAT);
                        SetShaderValue(instShader, iInstModeLoc, &modeRock, SHADER_UNIFORM_INT);
                        DrawMeshInstanced(rockMesh, matInstanced, visibleProps.rocks.data(), static_cast<int>(visibleProps.rocks.size()));
                    }
                    if (!visibleProps.oakTrunks.empty()) {
                        matInstanced.maps[MATERIAL_MAP_ALBEDO].texture = barkOakTex;
                        SetShaderValue(instShader, iWindLoc, &zeroWind, SHADER_UNIFORM_FLOAT);
                        SetShaderValue(instShader, iInstModeLoc, &modeBark, SHADER_UNIFORM_INT);
                        DrawMeshInstanced(oakTrunkMesh, matInstanced, visibleProps.oakTrunks.data(), static_cast<int>(visibleProps.oakTrunks.size()));
                    }
                    if (!visibleProps.pineTrunks.empty()) {
                        matInstanced.maps[MATERIAL_MAP_ALBEDO].texture = barkPineTex;
                        SetShaderValue(instShader, iWindLoc, &zeroWind, SHADER_UNIFORM_FLOAT);
                        SetShaderValue(instShader, iInstModeLoc, &modeBark, SHADER_UNIFORM_INT);
                        DrawMeshInstanced(pineTrunkMesh, matInstanced, visibleProps.pineTrunks.data(), static_cast<int>(visibleProps.pineTrunks.size()));
                    }
                    if (!visibleProps.grass.empty()) {
                        SetShaderValue(instShader, iWindLoc, &grassWind, SHADER_UNIFORM_FLOAT);
                        SetShaderValue(instShader, iInstModeLoc, &modeGrass, SHADER_UNIFORM_INT);
                        DrawMeshInstanced(grassMesh, matInstanced, visibleProps.grass.data(), static_cast<int>(visibleProps.grass.size()));
                    }

                    // Tarjetas alpha-cutout a doble cara (copas, arbustos, flores, juncos)
                    if (foliageAtlasTex.id != 0) {
                        matInstanced.maps[MATERIAL_MAP_ALBEDO].texture = foliageAtlasTex;
                        SetShaderValue(instShader, iInstModeLoc, &modeAtlas, SHADER_UNIFORM_INT);
                        rlDisableBackfaceCulling();
                        if (!visibleProps.oakCanopies.empty()) {
                            SetShaderValue(instShader, iWindLoc, &treeWind, SHADER_UNIFORM_FLOAT);
                            DrawMeshInstanced(oakCanopyMesh, matInstanced, visibleProps.oakCanopies.data(), static_cast<int>(visibleProps.oakCanopies.size()));
                        }
                        if (!visibleProps.pineCanopies.empty()) {
                            SetShaderValue(instShader, iWindLoc, &treeWind, SHADER_UNIFORM_FLOAT);
                            DrawMeshInstanced(pineCanopyMesh, matInstanced, visibleProps.pineCanopies.data(), static_cast<int>(visibleProps.pineCanopies.size()));
                        }
                        if (!visibleProps.bushes.empty()) {
                            SetShaderValue(instShader, iWindLoc, &treeWind, SHADER_UNIFORM_FLOAT);
                            DrawMeshInstanced(bushMesh, matInstanced, visibleProps.bushes.data(), static_cast<int>(visibleProps.bushes.size()));
                        }
                        if (!visibleProps.flowers.empty()) {
                            SetShaderValue(instShader, iWindLoc, &grassWind, SHADER_UNIFORM_FLOAT);
                            DrawMeshInstanced(flowerMesh, matInstanced, visibleProps.flowers.data(), static_cast<int>(visibleProps.flowers.size()));
                        }
                        if (!visibleProps.reeds.empty()) {
                            SetShaderValue(instShader, iWindLoc, &grassWind, SHADER_UNIFORM_FLOAT);
                            DrawMeshInstanced(reedMesh, matInstanced, visibleProps.reeds.data(), static_cast<int>(visibleProps.reeds.size()));
                        }
                        rlEnableBackfaceCulling();
                    }
                }

                if (cameraGravity && thirdPerson) {
                    // Sombra proyectada en el suelo bajo el personaje
                    float shadowSurfR = planeta.getRadiusAt(camUp);
                    float shadowHeight = std::max(0.0f, Vector3Length(playerPos) - shadowSurfR);
                    float shadowSize = std::max(0.18f, 0.50f - shadowHeight * 0.015f);
                    Vector3 shadowPos = Vector3Scale(camUp, shadowSurfR + 0.08f);
                    DrawCylinderEx(shadowPos, Vector3Add(shadowPos, Vector3Scale(camUp, 0.04f)), shadowSize, shadowSize, 12, ColorAlpha(BLACK, 0.42f));

                    bool playerInWater = renderWater && camHit.hasWater && (Vector3Length(playerPos) + 0.8f < camHit.waterRadius);
                    DrawAdventurer3D(
                        playerPos,
                        camUp,
                        avatarForward,
                        bobPhase,
                        std::min(1.0f, horizSpeed / 7.5f),
                        isGrounded,
                        isGliding,
                        playerInWater,
                        strafeTilt
                    );
                }

                if (renderWater) {
                    planeta.drawWater(matWater, frustum);
                }

                rlDisableDepthMask();
                rlSetCullFace(RL_CULL_FACE_FRONT);
                DrawModel(atmoModel, Vector3{ 0, 0, 0 }, 1.0f, WHITE);
                rlSetCullFace(RL_CULL_FACE_BACK);
                rlEnableDepthMask();

                if (ball.active) {
                    DrawSphere(ball.position, ball.radius, RED);
                    DrawSphereWires(ball.position, ball.radius, 10, 10, MAROON);

                    float forceLen = Vector3Length(ball.tangentForceDir);
                    if (forceLen > 0.01f) {
                        Vector3 fNorm = Vector3Scale(ball.tangentForceDir, 1.0f / forceLen);
                        Vector3 vectorEnd = Vector3Add(ball.position, Vector3Scale(fNorm, 6.0f));
                        DrawLine3D(ball.position, vectorEnd, YELLOW);
                        DrawSphere(vectorEnd, 0.35f, YELLOW);
                    }
                }
            EndMode3D();

            if (isUnderwater) {
                DrawRectangle(0, 0, screenWidth, screenHeight, ColorAlpha(Color{ 15, 95, 175, 255 }, 0.35f));
                DrawText("SUMERGIDO EN LAGO / OCEANO", screenWidth / 2 - 140, 115, 18, SKYBLUE);
            }

            // --- HUD SUPERIOR ---
            DrawRectangle(0, 0, screenWidth, 105, ColorAlpha(BLACK, 0.38f));
            DrawText("PLANETA CUBE-SPHERE (R = 10 km | AVENTURA 3a/1a PERSONA)", 320, 18, 18, WHITE);
            DrawText("WASD: Mover | CTRL: Sprint | ESPACIO: Saltar/Paravela | C: 3a/1a Pers. | M: Mapa | O: Orbita | G: Vuelo", 320, 44, 12, LIGHTGRAY);

            float elevTerrain = camHit.terrainRadius - Terrain::PLANET_RADIUS;
            const char* modeLabel = !cameraGravity ? "VUELO LIBRE"
                : (isGliding ? "PARAVELA (ESPACIO)" : (isGrounded ? "AVENTURA - SUELO" : "EN EL AIRE (ESPACIO: PARAVELA)"));
            DrawText(
                TextFormat(
                    "%s | Elevacion: %.1f m | Altitud: %.1f m | Tierra: %.1f%%",
                    modeLabel,
                    elevTerrain,
                    altAboveTerrain,
                    planeta.getLandPercentage()
                ),
                320, 68, 14, !cameraGravity ? SKYBLUE : (isGliding ? GOLD : LIME)
            );

            // --- MAPA PLANETARIO (1: Globo Ortográfico centrado en jugador, 2: Mapamundi Completo) ---
            if (mapMode == 1) {
                float radarRadius = 104.0f;
                float cx = screenWidth - radarRadius - 24.0f;
                float cy = screenHeight - radarRadius - 24.0f;

                Vector3 mapRight = Vector3Normalize(Vector3CrossProduct(camForward, camUp));
                SetShaderValue(globeShader, gCamUpLoc, &camUp, SHADER_UNIFORM_VEC3);
                SetShaderValue(globeShader, gCamForwardLoc, &camForward, SHADER_UNIFORM_VEC3);
                SetShaderValue(globeShader, gCamRightLoc, &mapRight, SHADER_UNIFORM_VEC3);

                DrawCircle(static_cast<int>(cx), static_cast<int>(cy), radarRadius + 4.0f, ColorAlpha(BLACK, 0.78f));
                DrawText(
                    TextFormat("GLOBO (M: Mapamundi) %.1f%%", planeta.getLandPercentage()),
                    static_cast<int>(cx - radarRadius),
                    static_cast<int>(cy - radarRadius - 20.0f),
                    12,
                    GOLD
                );

                BeginShaderMode(globeShader);
                    DrawTexturePro(
                        worldMapTex,
                        Rectangle{ 0, 0, static_cast<float>(worldMapTex.width), static_cast<float>(worldMapTex.height) },
                        Rectangle{ cx - radarRadius, cy - radarRadius, radarRadius * 2.0f, radarRadius * 2.0f },
                        Vector2{ 0, 0 },
                        0.0f,
                        WHITE
                    );
                EndShaderMode();

                DrawCircleLines(static_cast<int>(cx), static_cast<int>(cy), radarRadius, WHITE);

                // Indicador del Norte geográfico en el borde del radar
                Vector3 northWorld = Vector3{ 0.0f, 1.0f, 0.0f };
                Vector3 northTang = Vector3Subtract(northWorld, Vector3Scale(camUp, Vector3DotProduct(northWorld, camUp)));
                if (Vector3Length(northTang) > 0.01f) {
                    northTang = Vector3Normalize(northTang);
                    float nE = Vector3DotProduct(northTang, mapRight);
                    float nF = Vector3DotProduct(northTang, camForward);
                    float nx = cx + nE * (radarRadius - 12.0f);
                    float ny = cy - nF * (radarRadius - 12.0f);
                    DrawCircle(static_cast<int>(nx), static_cast<int>(ny), 9.0f, ColorAlpha(BLACK, 0.7f));
                    DrawText("N", static_cast<int>(nx - 3), static_cast<int>(ny - 6), 12, RED);
                }

                // Jugador en el centro mirando siempre hacia arriba del radar
                DrawTriangle(
                    Vector2{ cx, cy - 8.0f },
                    Vector2{ cx - 5.0f, cy + 5.0f },
                    Vector2{ cx + 5.0f, cy + 5.0f },
                    YELLOW
                );
                DrawCircle(static_cast<int>(cx), static_cast<int>(cy), 3.0f, RED);
            } else if (mapMode == 2) {
                Rectangle mapRect = { (screenWidth - 720.0f) * 0.5f, (screenHeight - 360.0f) * 0.5f + 25.0f, 720.0f, 360.0f };

                DrawRectangle(static_cast<int>(mapRect.x - 4), static_cast<int>(mapRect.y - 24), static_cast<int>(mapRect.width + 8), static_cast<int>(mapRect.height + 28), ColorAlpha(BLACK, 0.78f));
                DrawRectangleLinesEx(Rectangle{ mapRect.x - 1, mapRect.y - 1, mapRect.width + 2, mapRect.height + 2 }, 1.5f, WHITE);

                const char* mapTitle = TextFormat("MAPAMUNDI PLANETARIO (M: Ocultar) - Seed %u - %.1f%% Tierra", currentSeed, planeta.getLandPercentage());
                DrawText(mapTitle, static_cast<int>(mapRect.x + 4), static_cast<int>(mapRect.y - 19), 12, GOLD);

                DrawTexturePro(
                    worldMapTex,
                    Rectangle{ 0, 0, static_cast<float>(worldMapTex.width), static_cast<float>(worldMapTex.height) },
                    mapRect,
                    Vector2{ 0, 0 },
                    0.0f,
                    WHITE
                );

                float lat = asinf(Clamp(camUp.y, -1.0f, 1.0f));
                float lon = atan2f(camUp.z, camUp.x);
                float nx = (lon + 3.14159265f) / (2.0f * 3.14159265f);
                float ny = (0.5f * 3.14159265f - lat) / 3.14159265f;

                float px = mapRect.x + nx * mapRect.width;
                float py = mapRect.y + ny * mapRect.height;

                Vector3 east = Vector3Normalize(Vector3{ -sinf(lon), 0.0f, cosf(lon) });
                Vector3 north = Vector3Normalize(Vector3CrossProduct(east, camUp));
                float dirE = Vector3DotProduct(camForward, east);
                float dirN = Vector3DotProduct(camForward, north);
                DrawLineEx(Vector2{ px, py }, Vector2{ px + dirE * 12.0f, py - dirN * 12.0f }, 2.0f, YELLOW);
                DrawCircle(static_cast<int>(px), static_cast<int>(py), 4.0f, RED);
                DrawCircleLines(static_cast<int>(px), static_cast<int>(py), 5.0f, WHITE);
            }

            // ---- PANEL DERECHO: RENDIMIENTO ----
            Color perfBtnColor = CheckCollisionPointRec(mousePos, perfBtn) && !IsCursorHidden() ? MAROON : DARKGRAY;
            DrawRectangleRec(perfBtn, perfBtnColor);
            DrawRectangleLinesEx(perfBtn, 1.0f, WHITE);
            DrawText(panelPerfExpanded ? "Ocultar Rendimiento" : "Ver Rendimiento", static_cast<int>(perfBtn.x + 20), static_cast<int>(perfBtn.y + 7), 14, WHITE);

            if (panelPerfExpanded) {
                Rectangle panelBox = { 1040.0f, 60.0f, 220.0f, 250.0f };
                DrawRectangleRec(panelBox, ColorAlpha(BLACK, 0.72f));
                DrawRectangleLinesEx(panelBox, 1.0f, perfBtnColor);

                DrawText(TextFormat("FPS: %i (%s)", GetFPS(), uiFPSLimitTab == 3 ? "MAX" : "LIM"), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 15), 14, LIME);
                DrawText(TextFormat("Frame: %.2f ms", GetFrameTime() * 1000.0f), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 40), 14, WHITE);
                DrawText(TextFormat("Chunks: %i/%i vis", planeta.getLastDrawnChunksCount(), planeta.getLoadedChunksCount()), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 66), 14, WHITE);
                DrawText(TextFormat("VRAM Mallas: %.2f MB", planeta.getEstimatedVRAMUsageMB()), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 92), 14, YELLOW);
                DrawText(TextFormat("RAM Base Geo: %.2f MB", planeta.getBaseRAMUsageMB()), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 116), 14, SKYBLUE);

                if (ball.active) {
                    float localSlope = planeta.getSlopeAt(ball.position);
                    float bSpeed = Vector3Length(ball.velocity);
                    DrawText("--- BOLA EN ESFERA ---", static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 148), 12, LIME);
                    DrawText(TextFormat("Pendiente: %.3f", localSlope), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 168), 12, WHITE);
                    DrawText(TextFormat("Velocidad: %.2f m/s", bSpeed), static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 188), 12, WHITE);
                } else {
                    DrawText("PULSA 'R' PARA SOLTAR BOLA", static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 158), 11, ORANGE);
                    DrawText("PULSA 'O' PARA VER ORBITA", static_cast<int>(panelBox.x + 15), static_cast<int>(panelBox.y + 178), 11, SKYBLUE);
                }

                DrawText(
                    IsCursorHidden() ? "MOUSE: BLOQUEADO (TAB)" : "MOUSE: LIBRE (TAB)",
                    static_cast<int>(panelBox.x + 15),
                    static_cast<int>(panelBox.y + 225),
                    11,
                    IsCursorHidden() ? RED : GREEN
                );
            }

            // ---- PANEL IZQUIERDO: AJUSTES (sin slider de escala tectónica) ----
            Color menuBtnColor = CheckCollisionPointRec(mousePos, menuBtn) && !IsCursorHidden() ? MAROON : DARKGRAY;
            DrawRectangleRec(menuBtn, menuBtnColor);
            DrawRectangleLinesEx(menuBtn, 1.0f, WHITE);
            DrawText(panelMenuExpanded ? "Ocultar Ajustes" : "Ver Ajustes", static_cast<int>(menuBtn.x + 80), static_cast<int>(menuBtn.y + 7), 14, WHITE);

            if (panelMenuExpanded) {
                Rectangle menuBox = { 20.0f, 60.0f, 280.0f, 486.0f };
                DrawRectangleRec(menuBox, ColorAlpha(BLACK, 0.78f));
                DrawRectangleLinesEx(menuBox, 1.0f, menuBtnColor);

                Rectangle speedSld = { 35.0f, 105.0f, 160.0f, 10.0f };
                DrawSlider(speedSld, "Velocidad Jugador (x)", &uiSpeedMult, 0.5f, 3.0f, GOLD, "%.2f");

                Rectangle lodSld = { 35.0f, 155.0f, 160.0f, 10.0f };
                if (DrawSlider(lodSld, "Detalle LOD (Quadtree)", &uiLodFactor, 1.2f, 4.0f, LIME, "%.2f")) {
                    planeta.setLodFactor(uiLodFactor);
                }

                Rectangle gravSld = { 35.0f, 205.0f, 160.0f, 10.0f };
                DrawSlider(gravSld, "Gravedad (-g * grad)", &uiGravity, 1.0f, 30.0f, RED, "%.2f");

                Rectangle fricSld = { 35.0f, 255.0f, 160.0f, 10.0f };
                DrawSlider(fricSld, "Friccion Fisica", &uiFriction, 0.0f, 2.0f, SKYBLUE, "%.2f");

                DrawText("Limite de FPS", 35, 285, 12, LIGHTGRAY);
                Rectangle tab30  = { 35.0f, 305.0f, 50.0f, 25.0f };
                Rectangle tab60  = { 90.0f, 305.0f, 50.0f, 25.0f };
                Rectangle tab144 = { 145.0f, 305.0f, 50.0f, 25.0f };
                Rectangle tabMax = { 200.0f, 305.0f, 50.0f, 25.0f };

                if (DrawButton(tab30, "30", uiFPSLimitTab == 0, VIOLET)) { uiFPSLimitTab = 0; SetTargetFPS(30); }
                if (DrawButton(tab60, "60", uiFPSLimitTab == 1, VIOLET)) { uiFPSLimitTab = 1; SetTargetFPS(60); }
                if (DrawButton(tab144, "144", uiFPSLimitTab == 2, VIOLET)) { uiFPSLimitTab = 2; SetTargetFPS(144); }
                if (DrawButton(tabMax, "MAX", uiFPSLimitTab == 3, VIOLET)) { uiFPSLimitTab = 3; SetTargetFPS(0); }

                Rectangle waterBtn = { 35.0f, 345.0f, 215.0f, 28.0f };
                if (DrawButton(waterBtn, renderWater ? "Oceanos / Lagos: ON" : "Oceanos / Lagos: OFF", renderWater, DARKBLUE)) {
                    renderWater = !renderWater;
                }

                Rectangle propBtn = { 35.0f, 382.0f, 215.0f, 28.0f };
                if (DrawButton(propBtn, renderProps ? "Hierba / Arboles: ON" : "Hierba / Arboles: OFF", renderProps, Color{ 34, 139, 34, 255 })) {
                    renderProps = !renderProps;
                }

                Rectangle mapBtn = { 35.0f, 419.0f, 215.0f, 28.0f };
                const char* mapBtnTxt = (mapMode == 0) ? "Mapa: OCULTO" : (mapMode == 1 ? "Mapa: GLOBO RADAR" : "Mapa: MAPAMUNDI");
                if (DrawButton(mapBtn, mapBtnTxt, mapMode > 0, DARKGREEN)) {
                    mapMode = (mapMode + 1) % 3;
                }

                Rectangle texBtn = { 35.0f, 456.0f, 215.0f, 28.0f };
                const char* texBtnTxt = (texQualityTab == 0) ? "Texturas PBR: OFF" : (texQualityTab == 1 ? "Texturas PBR: 1K (DXT5)" : "Texturas PBR: 512px");
                if (DrawButton(texBtn, texBtnTxt, texQualityTab > 0, Color{ 168, 92, 24, 255 })) {
                    texQualityTab = (texQualityTab + 1) % 3;
                    int reqSize = (texQualityTab == 1) ? 1024 : (texQualityTab == 2 ? 512 : 0);
                    hasTexturesFlag = LoadTerrainTextureArrays(reqSize, albedoArrTex, normalArrTex, texAvgColors) ? 1 : 0;
                }

                Rectangle seedBtn = { 35.0f, 494.0f, 215.0f, 30.0f };
                if (DrawButton(seedBtn, "Generar Nuevo Planeta", false, GOLD)) {
                    currentSeed = static_cast<unsigned int>(GetRandomValue(10000, 99999));
                    planeta.setConfig(currentSeed, fixedScale);
                    UnloadTexture(worldMapTex);
                    worldMapTex = BuildWorldMapTexture(planeta, 512, 256);
                    propsValid = false;
                }
            }

        EndDrawing();
    }

    UnloadTexture2DArray(albedoArrTex);
    UnloadTexture2DArray(normalArrTex);

    UnloadMesh(grassMesh);
    UnloadMesh(flowerMesh);
    UnloadMesh(reedMesh);
    UnloadMesh(bushMesh);
    UnloadMesh(rockMesh);
    UnloadMesh(oakTrunkMesh);
    UnloadMesh(oakCanopyMesh);
    UnloadMesh(pineTrunkMesh);
    UnloadMesh(pineCanopyMesh);
    matInstanced.maps[MATERIAL_MAP_ALBEDO].texture = Texture2D{ 0 };
    if (foliageAtlasTex.id != 0) UnloadTexture(foliageAtlasTex);
    if (barkOakTex.id != 0) UnloadTexture(barkOakTex);
    if (barkPineTex.id != 0) UnloadTexture(barkPineTex);
    // UnloadMaterial y UnloadModel ya liberan los shaders asociados en raylib 5.5
    UnloadMaterial(matInstanced);
    UnloadModel(skyModel);
    UnloadShader(globeShader);
    UnloadTexture(worldMapTex);
    UnloadModel(atmoModel);
    UnloadMaterial(matWater);
    UnloadMaterial(matTerrain);

    CloseWindow();
    return 0;
}
