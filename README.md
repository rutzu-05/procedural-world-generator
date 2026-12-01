# Procedural Planet & World Generator

A real-time **procedural world generator** built in **C++17** and **Raylib** focused on physically grounded terrain, hydrological simulation, ecological prop placement, and high runtime performance—while keeping visual styling decoupled so the underlying world data can drive anything from stylized to realistic aesthetics.

## Core Architecture

- **Closed Cubed-Sphere Proto-Planet (`Terrain.h`, `Terrain.cpp`):**
  - 10 km planetary radius (`PLANET_RADIUS = 10000.0f`, ~62.8 km circumference) mapped across 6 cubed-sphere faces (`BASE_RES = 192`).
  - Adaptive **Quadtree LOD** (`CHUNK_QUADS = 32`, `MAX_LOD_DEPTH = 8`) reaching ~1.9 m/triangle near the camera.
  - Camera frustum and spherical horizon culling (`CameraFrustum`) to minimize draw calls and VRAM usage.
- **Geological & Hydrological Simulation:**
  - Procedural tectonic plates (`TectonicPlate`), impact craters (`ImpactCrater`), and 3D FBM/Perlin noise.
  - Priority-flood depression filling, lake filtering, and deterministic flow/erosion passes (`runPriorityFlood`, `runFlowAndErosion`) stored in a fixed geological RAM layer.
- **Ecological Prop & Biome Placement:**
  - Surface sampling (`SurfaceProps`: elevation, slope, water flux, temperature, humidity, forest density).
  - Deterministic instancing lists (`PropInstanceLists`) for grass, flowers, bushes, reeds, rocks, oak trees, and pine trees via `gatherNearbyProps`.
- **Rendering & Textures (`TextureArray.h`, `TextureArray.cpp`):**
  - GPU `GL_TEXTURE_2D_ARRAY` pipeline with mipmaps, trilinear/anisotropic filtering, optional DXT5 compression, and PBR source textures under `assets/textures_src/`.
  - 2D equirectangular world map export (`generateWorldMapImage`).

## Project Structure

```text
├── main.cpp             # Application entry point, camera, physics probe, UI controls & rendering loop
├── Terrain.h / .cpp     # Cubed-sphere quadtree LOD, tectonics, hydrology, erosion & ecological props
├── TextureArray.h / .cpp# OpenGL GL_TEXTURE_2D_ARRAY loader & GPU binding utilities
├── assets/textures_src/ # PBR terrain & bark diffuse/normal/roughness/displacement textures & foliage atlas
├── compile_flags.txt    # Clangd C++17 & Raylib include configuration
└── .vscode/             # Editor IntelliSense configuration
```

## Roadmap

- Realistic rule-based procedural generation for rocks, trees, bushes, and ground flora.
- Performance optimization for large-scale instancing, LOD transitions, and asynchronous chunk generation.
- Decoupled rendering/style profiles so the same world simulation can target stylized or photorealistic aesthetics.

## Building

### Windows (MSVC + Raylib 5.5)
Place Raylib 5.5 (`raylib-5.5_win64_msvc16`) under `raylib/` (ignored by Git) and compile with MSVC targeting C++17, linking `raylib.lib`, `opengl32.lib`, `gdi32.lib`, and `winmm.lib`.

### Linux / WSL2
Install `raylib` (5.x) development libraries and compile with C++17:

```bash
g++ -std=c++17 -O2 main.cpp Terrain.cpp TextureArray.cpp -lraylib -lGL -lm -lpthread -ldl -lrt -lX11 -o terrain
```
