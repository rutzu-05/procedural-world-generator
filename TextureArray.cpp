#include "TextureArray.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <GL/gl.h>
#include <algorithm>
#include <cstddef>

namespace {
constexpr GLenum kGL_TEXTURE_2D_ARRAY = 0x8C1A;
constexpr GLenum kGL_TEXTURE0 = 0x84C0;
constexpr GLenum kGL_LINEAR_MIPMAP_LINEAR = 0x2703;
constexpr GLenum kGL_RGBA8 = 0x8058;
constexpr GLenum kGL_COMPRESSED_RGBA_S3TC_DXT5_EXT = 0x83F3;
constexpr GLenum kGL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE;
constexpr GLenum kGL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF;

typedef void (APIENTRY *PFNGLTEXIMAGE3DPROC)(GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const void* pixels);
typedef void (APIENTRY *PFNGLGENERATEMIPMAPPROC)(GLenum target);
typedef void (APIENTRY *PFNGLACTIVETEXTUREPROC)(GLenum texture);
typedef void (APIENTRY *PFNGLUSEPROGRAMPROC)(GLuint program);
typedef void (APIENTRY *PFNGLUNIFORM1IPROC)(GLint location, GLint v0);

PFNGLTEXIMAGE3DPROC pglTexImage3D = nullptr;
PFNGLGENERATEMIPMAPPROC pglGenerateMipmap = nullptr;
PFNGLACTIVETEXTUREPROC pglActiveTexture = nullptr;
PFNGLUSEPROGRAMPROC pglUseProgram = nullptr;
PFNGLUNIFORM1IPROC pglUniform1i = nullptr;

void EnsureGLProcs() {
    if (!pglTexImage3D) pglTexImage3D = reinterpret_cast<PFNGLTEXIMAGE3DPROC>(wglGetProcAddress("glTexImage3D"));
    if (!pglGenerateMipmap) pglGenerateMipmap = reinterpret_cast<PFNGLGENERATEMIPMAPPROC>(wglGetProcAddress("glGenerateMipmap"));
    if (!pglActiveTexture) pglActiveTexture = reinterpret_cast<PFNGLACTIVETEXTUREPROC>(wglGetProcAddress("glActiveTexture"));
    if (!pglUseProgram) pglUseProgram = reinterpret_cast<PFNGLUSEPROGRAMPROC>(wglGetProcAddress("glUseProgram"));
    if (!pglUniform1i) pglUniform1i = reinterpret_cast<PFNGLUNIFORM1IPROC>(wglGetProcAddress("glUniform1i"));
}
} // namespace

unsigned int CreateTexture2DArrayRGBA(int width, int height, int layers, const unsigned char* data, bool compressDXT5) {
    EnsureGLProcs();
    if (!pglTexImage3D || !pglGenerateMipmap || !data || width <= 0 || height <= 0 || layers <= 0) {
        return 0;
    }

    GLuint texId = 0;
    glGenTextures(1, &texId);
    glBindTexture(kGL_TEXTURE_2D_ARRAY, texId);

    GLint internalFmt = compressDXT5 ? static_cast<GLint>(kGL_COMPRESSED_RGBA_S3TC_DXT5_EXT) : static_cast<GLint>(kGL_RGBA8);
    pglTexImage3D(kGL_TEXTURE_2D_ARRAY, 0, internalFmt, width, height, layers, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    pglGenerateMipmap(kGL_TEXTURE_2D_ARRAY);

    glTexParameteri(kGL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(kGL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(kGL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, kGL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(kGL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    GLfloat maxAniso = 1.0f;
    glGetFloatv(kGL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxAniso);
    if (maxAniso > 1.0f) {
        glTexParameterf(kGL_TEXTURE_2D_ARRAY, kGL_TEXTURE_MAX_ANISOTROPY_EXT, std::min(8.0f, maxAniso));
    }

    glBindTexture(kGL_TEXTURE_2D_ARRAY, 0);
    return static_cast<unsigned int>(texId);
}

void BindTexture2DArray(int shaderProgramId, int uniformLoc, int texUnit, unsigned int texId) {
    EnsureGLProcs();
    if (!pglActiveTexture || !pglUseProgram || !pglUniform1i || texId == 0 || uniformLoc < 0) return;

    pglActiveTexture(kGL_TEXTURE0 + texUnit);
    glBindTexture(kGL_TEXTURE_2D_ARRAY, static_cast<GLuint>(texId));
    pglUseProgram(static_cast<GLuint>(shaderProgramId));
    pglUniform1i(uniformLoc, texUnit);
    pglActiveTexture(kGL_TEXTURE0);
}

void UnloadTexture2DArray(unsigned int texId) {
    if (texId != 0) {
        GLuint id = static_cast<GLuint>(texId);
        glDeleteTextures(1, &id);
    }
}
