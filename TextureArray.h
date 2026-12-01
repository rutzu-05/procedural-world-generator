#ifndef TEXTURE_ARRAY_H
#define TEXTURE_ARRAY_H

// Crea un GL_TEXTURE_2D_ARRAY (RGBA8) a partir de capas RGBA contiguas en memoria,
// genera mipmaps en GPU y habilita filtrado trilineal + anisotrópico.
unsigned int CreateTexture2DArrayRGBA(int width, int height, int layers, const unsigned char* data, bool compressDXT5 = false);

// Vincula un GL_TEXTURE_2D_ARRAY al texture unit indicado (0..15) y asigna el uniform del shader.
void BindTexture2DArray(int shaderProgramId, int uniformLoc, int texUnit, unsigned int texId);

// Libera el texture array de VRAM.
void UnloadTexture2DArray(unsigned int texId);

#endif
