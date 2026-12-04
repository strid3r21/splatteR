#include "splat_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace splatter {
namespace {

constexpr int kTexWidth = 2048;
constexpr uint32_t kBins = 65536;

// ---- draw: identical splat maths to the web player (frontend/src/video/splatRenderer.ts)
const char* kVert = R"(#version 310 es
precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D u_data;
uniform mat4 u_proj;
uniform mat4 u_view;
uniform vec2 u_focal;
uniform vec2 u_viewport;
uniform float u_maxRadius;
uniform vec3 u_bmin;
uniform vec3 u_bext;
uniform float u_lsmin;
uniform float u_lsrange;

layout(location = 0) in uint a_index;

out vec4 v_color;
out vec2 v_pos;

const vec2 kCorners[4] = vec2[4](vec2(-3.0, -3.0), vec2(3.0, -3.0), vec2(3.0, 3.0), vec2(-3.0, 3.0));

float i8(uint b) { int v = int(b); return float(v > 127 ? v - 256 : v) / 127.0; }

void main() {
  vec2 a_corner = kCorners[gl_VertexID];
  ivec2 tc = ivec2(int(a_index & 2047u), int(a_index >> 11u));
  uvec4 t = texelFetch(u_data, tc, 0);
  vec3 p = u_bmin + u_bext * vec3(float(t.x & 0xFFFFu), float(t.x >> 16u), float(t.y & 0xFFFFu)) / 65535.0;
  vec4 cam = u_view * vec4(p, 1.0);
  vec4 clip = u_proj * cam;
  float clipb = 1.2 * clip.w;
  if (cam.z < 0.02 || clip.x < -clipb || clip.x > clipb || clip.y < -clipb || clip.y > clipb) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  vec3 s = exp(vec3(float((t.y >> 16u) & 0xFFu), float(t.y >> 24u), float(t.z & 0xFFu)) / 255.0 * u_lsrange + u_lsmin);
  vec3 qv = vec3(i8((t.z >> 8u) & 0xFFu), i8((t.z >> 16u) & 0xFFu), i8(t.z >> 24u));
  vec4 q = normalize(vec4(sqrt(max(0.0, 1.0 - dot(qv, qv))), qv));
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
    2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
    2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
  mat3 M = R * mat3(s.x, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, s.z);
  mat3 cov3d = M * transpose(M);

  float iz = 1.0 / cam.z;
  mat3 J = mat3(
    u_focal.x * iz, 0.0, 0.0,
    0.0, -u_focal.y * iz, 0.0,
    -u_focal.x * cam.x * iz * iz, u_focal.y * cam.y * iz * iz, 0.0);
  mat3 T = J * mat3(u_view);
  mat3 cov2d = T * cov3d * transpose(T);
  float a = cov2d[0][0] + 0.3;
  float d = cov2d[1][1] + 0.3;
  float b = cov2d[0][1];
  float mid = 0.5 * (a + d);
  float rad = length(vec2(0.5 * (a - d), b));
  float l1 = mid + rad;
  float l2 = mid - rad;
  if (l2 <= 0.0) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec2 e1 = vec2(b, l1 - a);
  e1 = dot(e1, e1) < 1e-12 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(e1);
  vec2 e2 = vec2(-e1.y, e1.x);

  v_color = vec4(float(t.w & 0xFFu), float((t.w >> 8u) & 0xFFu), float((t.w >> 16u) & 0xFFu), float(t.w >> 24u)) / 255.0;
  float lim = min(3.0, sqrt(max(0.0, 2.0 * log(255.0 * v_color.a))));
  if (lim < 0.05) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  v_pos = a_corner * (lim / 3.0);
  vec2 offsetPx = v_pos.x * min(sqrt(l1), u_maxRadius) * e1 + v_pos.y * min(sqrt(l2), u_maxRadius) * e2;
  gl_Position = vec4(clip.xy / clip.w + offsetPx * 2.0 / u_viewport, 0.0, 1.0);
}
)";

// Same as kFrag but blends itself with framebuffer fetch (tile memory on Quest / phones):
// pixels that are already opaque skip the Gaussian maths and the write entirely.
const char* kFragFetch = R"(#version 310 es
#extension GL_EXT_shader_framebuffer_fetch : require
precision highp float;
in vec4 v_color;
in vec2 v_pos;
inout vec4 fragColor;
void main() {
  vec4 dst = fragColor;
  if (dst.a > 0.996) discard;  // already covered: nothing behind can show
  float r2 = dot(v_pos, v_pos);
  if (r2 > 9.0) discard;
  float alpha = min(0.99, exp(-0.5 * r2) * v_color.a);
  if (alpha < 1.0 / 255.0) discard;
  fragColor = dst + (1.0 - dst.a) * vec4(v_color.rgb * alpha, alpha);  // "under"
}
)";

const char* kFrag = R"(#version 310 es
precision highp float;
in vec4 v_color;
in vec2 v_pos;
out vec4 fragColor;
void main() {
  float r2 = dot(v_pos, v_pos);
  if (r2 > 9.0) discard;
  float alpha = min(0.99, exp(-0.5 * r2) * v_color.a);
  if (alpha < 1.0 / 255.0) discard;
  fragColor = vec4(v_color.rgb * alpha, alpha);  // premultiplied, composited "under"
}
)";

// ---- sort pass 1: depth key per visible splat + histogram
const char* kKeyCs = R"(#version 310 es
layout(local_size_x = 256) in;
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_data;
uniform uint u_count;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_bmin;
uniform vec3 u_bext;
uniform float u_zmin;
uniform float u_zscale;
uniform float u_margin;
uniform float u_fy;        // focal length (px) of the sort view
uniform float u_lsmin;
uniform float u_lsrange;
uniform float u_minPx;     // level of detail: skip splats smaller than this (px, x opacity)
layout(std430, binding = 0) writeonly buffer Keys { uint keys[]; };
layout(std430, binding = 1) buffer Hist { uint hist[]; };
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= u_count) return;
  uvec4 t = texelFetch(u_data, ivec2(int(i & 2047u), int(i >> 11u)), 0);
  vec3 p = u_bmin + u_bext * vec3(float(t.x & 0xFFFFu), float(t.x >> 16u), float(t.y & 0xFFFFu)) / 65535.0;
  vec4 cam = u_view * vec4(p, 1.0);
  vec4 clip = u_proj * cam;
  float cb = u_margin * clip.w;
  if (cam.z < 0.02 || abs(clip.x) > cb || abs(clip.y) > cb || (t.w >> 24u) < 1u) {
    keys[i] = 0xFFFFFFFFu;
    return;
  }
  if (u_minPx > 0.0) {
    // largest axis, 2 sigma, in pixels, weighted by opacity: tiny faint splats barely show
    float ls = float(max(max((t.y >> 16u) & 0xFFu, t.y >> 24u), t.z & 0xFFu)) / 255.0 * u_lsrange + u_lsmin;
    float px = 2.0 * exp(ls) * u_fy / cam.z * (float(t.w >> 24u) / 255.0);
    if (px < u_minPx) {
      keys[i] = 0xFFFFFFFFu;
      return;
    }
  }
  // near first: the draw composites front to back ("under")
  uint k = uint(clamp((cam.z - u_zmin) * u_zscale, 0.0, 65535.0));
  keys[i] = k;
  atomicAdd(hist[k], 1u);
}
)";

// ---- sort pass 2: exclusive prefix sum of the 65536 bins (one workgroup) + draw count
const char* kScanCs = R"(#version 310 es
layout(local_size_x = 1024) in;
layout(std430, binding = 1) buffer Hist { uint hist[]; };
layout(std430, binding = 2) buffer Cmd { uint cmd[4]; };
layout(std430, binding = 5) buffer Disp { uint disp[3]; };  // prepare pass work groups
shared uint part[1024];
void main() {
  uint t = gl_LocalInvocationID.x;
  uint base = t * 64u;
  uint s = 0u;
  for (uint j = 0u; j < 64u; j++) s += hist[base + j];
  part[t] = s;
  barrier();
  for (uint off = 1u; off < 1024u; off <<= 1u) {
    uint v = t >= off ? part[t - off] : 0u;
    barrier();
    part[t] += v;
    barrier();
  }
  uint run = part[t] - s;
  for (uint j = 0u; j < 64u; j++) {
    uint c = hist[base + j];
    hist[base + j] = run;
    run += c;
  }
  if (t == 1023u) {
    cmd[0] = 4u;        // vertices per quad
    cmd[1] = part[t];   // visible splats
    cmd[2] = 0u;
    cmd[3] = 0u;
    disp[0] = (part[t] + 255u) / 256u;
    disp[1] = 1u;
    disp[2] = 1u;
  }
}
)";

// ---- sort pass 3: scatter indices into their bins (order inside a bin doesn't matter:
// a bin is 1/65536 of the depth range)
const char* kScatterCs = R"(#version 310 es
layout(local_size_x = 256) in;
uniform uint u_count;
layout(std430, binding = 0) readonly buffer Keys { uint keys[]; };
layout(std430, binding = 1) buffer Hist { uint hist[]; };
layout(std430, binding = 3) writeonly buffer Order { uint order[]; };
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= u_count) return;
  uint k = keys[i];
  if (k == 0xFFFFFFFFu) return;
  order[atomicAdd(hist[k], 1u)] = i;
}
)";

// ---- prepared drawing: each visible splat's screen footprint computed once per view
// (instead of once per quad corner), written in draw order. Same maths as kVert.
const char* kPrepCs = R"(#version 310 es
layout(local_size_x = 256) in;
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_data;
uniform int u_views;
uniform mat4 u_view[2];
uniform mat4 u_proj[2];
uniform vec2 u_focal[2];
uniform vec2 u_viewport[2];
uniform float u_maxRadius;
uniform vec3 u_bmin;
uniform vec3 u_bext;
uniform float u_lsmin;
uniform float u_lsrange;
layout(std430, binding = 2) readonly buffer Cmd { uint cmd[4]; };
layout(std430, binding = 3) readonly buffer Order { uint order[]; };
layout(std430, binding = 4) writeonly buffer Pre { uint pre[]; };  // 5 uints per splat per view

float i8(uint b) { int v = int(b); return float(v > 127 ? v - 256 : v) / 127.0; }

void main() {
  uint i = gl_GlobalInvocationID.x;
  if (i >= cmd[1]) return;
  uint idx = order[i];
  uvec4 t = texelFetch(u_data, ivec2(int(idx & 2047u), int(idx >> 11u)), 0);
  vec3 p = u_bmin + u_bext * vec3(float(t.x & 0xFFFFu), float(t.x >> 16u), float(t.y & 0xFFFFu)) / 65535.0;
  vec3 s = exp(vec3(float((t.y >> 16u) & 0xFFu), float(t.y >> 24u), float(t.z & 0xFFu)) / 255.0 * u_lsrange + u_lsmin);
  vec3 qv = vec3(i8((t.z >> 8u) & 0xFFu), i8((t.z >> 16u) & 0xFFu), i8(t.z >> 24u));
  vec4 q = normalize(vec4(sqrt(max(0.0, 1.0 - dot(qv, qv))), qv));
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(
    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y),
    2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x),
    2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));
  mat3 M = R * mat3(s.x, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, s.z);
  mat3 cov3d = M * transpose(M);
  for (int v = 0; v < u_views; v++) {
    uint base = (i * uint(u_views) + uint(v)) * 5u;
    vec4 cam = u_view[v] * vec4(p, 1.0);
    vec4 clip = u_proj[v] * cam;
    float clipb = 1.2 * clip.w;
    bool drop = cam.z < 0.02 || clip.x < -clipb || clip.x > clipb || clip.y < -clipb || clip.y > clipb;
    vec2 a1 = vec2(0.0), a2 = vec2(0.0);
    if (!drop) {
      float iz = 1.0 / cam.z;
      mat3 J = mat3(
        u_focal[v].x * iz, 0.0, 0.0,
        0.0, -u_focal[v].y * iz, 0.0,
        -u_focal[v].x * cam.x * iz * iz, u_focal[v].y * cam.y * iz * iz, 0.0);
      mat3 T = J * mat3(u_view[v]);
      mat3 cov2d = T * cov3d * transpose(T);
      float a = cov2d[0][0] + 0.3;
      float d = cov2d[1][1] + 0.3;
      float b = cov2d[0][1];
      float mid = 0.5 * (a + d);
      float rad = length(vec2(0.5 * (a - d), b));
      float l1 = mid + rad;
      float l2 = mid - rad;
      if (l2 <= 0.0) {
        drop = true;
      } else {
        vec2 e1 = vec2(b, l1 - a);
        e1 = dot(e1, e1) < 1e-12 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(e1);
        vec2 e2 = vec2(-e1.y, e1.x);
        a1 = min(sqrt(l1), u_maxRadius) * e1 * 2.0 / u_viewport[v];
        a2 = min(sqrt(l2), u_maxRadius) * e2 * 2.0 / u_viewport[v];
      }
    }
    vec2 ndc = drop ? vec2(0.0) : clip.xy / clip.w;
    pre[base] = floatBitsToUint(ndc.x);
    pre[base + 1u] = floatBitsToUint(ndc.y);
    pre[base + 2u] = packHalf2x16(a1);
    pre[base + 3u] = packHalf2x16(a2);
    pre[base + 4u] = drop ? 0u : t.w;
  }
}
)";

const char* kPrepVert = R"(#version 310 es
precision highp float;
layout(location = 0) in uvec4 a_geom;  // ndc.x, ndc.y (float bits), axis 1, axis 2 (half2)
layout(location = 1) in uint a_color;  // rgba8, alpha 0 = not drawn
out vec4 v_color;
out vec2 v_pos;
const vec2 kCorners[4] = vec2[4](vec2(-3.0, -3.0), vec2(3.0, -3.0), vec2(3.0, 3.0), vec2(-3.0, 3.0));
void main() {
  v_color = vec4(float(a_color & 0xFFu), float((a_color >> 8u) & 0xFFu), float((a_color >> 16u) & 0xFFu),
                 float(a_color >> 24u)) / 255.0;
  float lim = min(3.0, sqrt(max(0.0, 2.0 * log(255.0 * v_color.a))));
  if ((a_color >> 24u) == 0u || lim < 0.05) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  v_pos = kCorners[gl_VertexID] * (lim / 3.0);
  vec2 ndc = vec2(uintBitsToFloat(a_geom.x), uintBitsToFloat(a_geom.y));
  gl_Position = vec4(ndc + v_pos.x * unpackHalf2x16(a_geom.z) + v_pos.y * unpackHalf2x16(a_geom.w), 0.0, 1.0);
}
)";

const char* kBgVert = R"(#version 310 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}
)";
const char* kBgFrag = R"(#version 310 es
precision mediump float;
uniform vec3 u_color;
out vec4 fragColor;
void main() { fragColor = vec4(u_color, 1.0); }
)";

GLuint compileShader(GLenum type, const char* src, std::string& err) {
  GLuint sh = glCreateShader(type);
  glShaderSource(sh, 1, &src, nullptr);
  glCompileShader(sh);
  GLint ok = 0;
  glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[2048] = {0};
    glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
    err = std::string("shader compile failed: ") + log;
    glDeleteShader(sh);
    return 0;
  }
  return sh;
}

GLuint linkProgram(GLuint prog, std::string& err) {
  glLinkProgram(prog);
  GLint ok = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[2048] = {0};
    glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    err = std::string("program link failed: ") + log;
    glDeleteProgram(prog);
    return 0;
  }
  return prog;
}

void mulPoint(const float* m, const float* p, float* out) {  // column-major m * (p, 1)
  for (int r = 0; r < 4; r++) out[r] = m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r];
}

}  // namespace

SplatRenderer::~SplatRenderer() {
  GLuint bufs[] = {keyBuf_, histBuf_, orderBuf_, indirectBuf_, dispatchBuf_, preBuf_};
  for (GLuint b : bufs)
    if (b) glDeleteBuffers(1, &b);
  if (dataTex_) glDeleteTextures(1, &dataTex_);
  if (vao_) glDeleteVertexArrays(1, &vao_);
  if (prepVao_) glDeleteVertexArrays(1, &prepVao_);
  GLuint progs[] = {bgProg_, drawProg_, keyProg_, scanProg_, scatterProg_, prepProg_, prepDrawProg_};
  for (GLuint p : progs)
    if (p) glDeleteProgram(p);
}

GLuint SplatRenderer::compileProgram(const char* vs, const char* fs) {
  GLuint v = compileShader(GL_VERTEX_SHADER, vs, error_);
  if (!v) return 0;
  GLuint f = compileShader(GL_FRAGMENT_SHADER, fs, error_);
  if (!f) return 0;
  GLuint p = glCreateProgram();
  glAttachShader(p, v);
  glAttachShader(p, f);
  p = linkProgram(p, error_);
  glDeleteShader(v);
  glDeleteShader(f);
  return p;
}

GLuint SplatRenderer::compileCompute(const char* cs) {
  GLuint c = compileShader(GL_COMPUTE_SHADER, cs, error_);
  if (!c) return 0;
  GLuint p = glCreateProgram();
  glAttachShader(p, c);
  p = linkProgram(p, error_);
  glDeleteShader(c);
  return p;
}

bool SplatRenderer::init(bool allowFetch) {
  const char* ext = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
  if (allowFetch && ext && std::strstr(ext, "GL_EXT_shader_framebuffer_fetch") && !std::getenv("SPLAT_NO_FETCH")) {
    std::string err = error_;
    drawProg_ = compileProgram(kVert, kFragFetch);
    fetchBlend_ = drawProg_ != 0;
    if (!drawProg_) error_ = err;  // fall back to fixed-function blending
  }
  if (!drawProg_) drawProg_ = compileProgram(kVert, kFrag);
  prepDrawProg_ = compileProgram(kPrepVert, fetchBlend_ ? kFragFetch : kFrag);
  prepProg_ = compileCompute(kPrepCs);
  bgProg_ = compileProgram(kBgVert, kBgFrag);
  keyProg_ = compileCompute(kKeyCs);
  scanProg_ = compileCompute(kScanCs);
  scatterProg_ = compileCompute(kScatterCs);
  if (!drawProg_ || !bgProg_ || !keyProg_ || !scanProg_ || !scatterProg_ || !prepDrawProg_ || !prepProg_) return false;

  glGenBuffers(1, &histBuf_);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, histBuf_);
  glBufferData(GL_SHADER_STORAGE_BUFFER, kBins * 4, nullptr, GL_DYNAMIC_COPY);
  glGenBuffers(1, &indirectBuf_);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, indirectBuf_);
  const uint32_t cmd[4] = {4, 0, 0, 0};
  glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(cmd), cmd, GL_DYNAMIC_COPY);
  glGenBuffers(1, &dispatchBuf_);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, dispatchBuf_);
  const uint32_t disp[3] = {0, 1, 1};
  glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(disp), disp, GL_DYNAMIC_COPY);
  glGenBuffers(1, &keyBuf_);
  glGenBuffers(1, &orderBuf_);
  glGenBuffers(1, &preBuf_);
  glGenVertexArrays(1, &vao_);
  glGenVertexArrays(1, &prepVao_);
  return glGetError() == GL_NO_ERROR || (error_ = "GL error during init", false);
}

bool SplatRenderer::reserve(uint32_t n) {
  GLint maxTex = 0;
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
  int rows = std::max(1, int((n + kTexWidth - 1) / kTexWidth));
  if (rows > maxTex) {
    error_ = "too many splats for this GPU";
    return false;
  }
  // splats as RGBA32UI texels, rows padded to the texture width
  if (!dataTex_ || rows > texRows_) {
    if (dataTex_) glDeleteTextures(1, &dataTex_);
    glGenTextures(1, &dataTex_);
    glBindTexture(GL_TEXTURE_2D, dataTex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32UI, kTexWidth, rows);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    texRows_ = rows;
  }
  if (n > capacity_) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, keyBuf_);
    glBufferData(GL_SHADER_STORAGE_BUFFER, std::max<size_t>(4, size_t(n) * 4), nullptr, GL_DYNAMIC_COPY);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, orderBuf_);
    glBufferData(GL_SHADER_STORAGE_BUFFER, std::max<size_t>(4, size_t(n) * 4), nullptr, GL_DYNAMIC_COPY);
    capacity_ = n;
    // the order buffer feeds the instanced index attribute
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, orderBuf_);
    glEnableVertexAttribArray(0);
    glVertexAttribIPointer(0, 1, GL_UNSIGNED_INT, 0, nullptr);
    glVertexAttribDivisor(0, 1);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }
  if (glGetError() != GL_NO_ERROR) {
    error_ = "GL error while reserving splat memory (out of GPU memory?)";
    return false;
  }
  return true;
}

void SplatRenderer::upload(const uint8_t* splats, uint32_t first, uint32_t n) {
  if (!n) return;
  glBindTexture(GL_TEXTURE_2D, dataTex_);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
  // a partial first row, whole rows, then a partial last row
  uint32_t idx = first;
  const uint8_t* p = splats;
  uint32_t left = n;
  uint32_t col = idx % kTexWidth;
  if (col) {
    uint32_t k = std::min(left, uint32_t(kTexWidth) - col);
    glTexSubImage2D(GL_TEXTURE_2D, 0, int(col), int(idx / kTexWidth), int(k), 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, p);
    idx += k; p += size_t(k) * 16; left -= k;
  }
  uint32_t rows = left / kTexWidth;
  if (rows) {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, int(idx / kTexWidth), kTexWidth, int(rows), GL_RGBA_INTEGER, GL_UNSIGNED_INT, p);
    idx += rows * kTexWidth; p += size_t(rows) * kTexWidth * 16; left -= rows * kTexWidth;
  }
  if (left)
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, int(idx / kTexWidth), int(left), 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, p);
}

void SplatRenderer::setFrame(uint32_t count, const float* bmin, const float* bmax, float logScaleMin,
                             float logScaleRange) {
  count_ = std::min(count, capacity_);
  std::memcpy(bmin_, bmin, 12);
  std::memcpy(bmax_, bmax, 12);
  lsMin_ = logScaleMin;
  lsRange_ = logScaleRange;
}

bool SplatRenderer::load(const uint8_t* data, size_t size, float logScaleMin, float logScaleRange) {
  if (size < 32 || std::memcmp(data, "SV16", 4) != 0) {
    error_ = "not an SV16 splat";
    return false;
  }
  uint32_t n;
  float bmin[3], bmax[3];
  std::memcpy(&n, data + 4, 4);
  std::memcpy(bmin, data + 8, 12);
  std::memcpy(bmax, data + 20, 12);
  if (size < 32 + size_t(n) * 16) {
    error_ = "truncated SV16 data";
    return false;
  }
  if (!reserve(n)) return false;
  upload(data + 32, 0, n);
  setFrame(n, bmin, bmax, logScaleMin, logScaleRange);
  if (glGetError() != GL_NO_ERROR) {
    error_ = "GL error while uploading the splat (out of GPU memory?)";
    return false;
  }
  return true;
}

void SplatRenderer::sort(const View& v, float cullMargin) {
  if (!count_) return;
  // depth range of the scene's box in this view
  float zmin = 1e30f, zmax = -1e30f;
  for (int c = 0; c < 8; c++) {
    float p[3] = {c & 1 ? bmax_[0] : bmin_[0], c & 2 ? bmax_[1] : bmin_[1], c & 4 ? bmax_[2] : bmin_[2]};
    float o[4];
    mulPoint(v.view, p, o);
    zmin = std::min(zmin, o[2]);
    zmax = std::max(zmax, o[2]);
  }
  zmin = std::max(zmin, 0.02f);
  zmax = std::max(zmax, zmin + 1e-3f);

  static const std::vector<uint32_t> zeros(kBins, 0);
  glBindBuffer(GL_SHADER_STORAGE_BUFFER, histBuf_);
  glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kBins * 4, zeros.data());

  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, keyBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, histBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, indirectBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, orderBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, dispatchBuf_);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, dataTex_);
  GLuint groups = (count_ + 255) / 256;

  glUseProgram(keyProg_);
  glUniform1i(glGetUniformLocation(keyProg_, "u_data"), 0);
  glUniform1ui(glGetUniformLocation(keyProg_, "u_count"), count_);
  glUniformMatrix4fv(glGetUniformLocation(keyProg_, "u_view"), 1, GL_FALSE, v.view);
  glUniformMatrix4fv(glGetUniformLocation(keyProg_, "u_proj"), 1, GL_FALSE, v.proj);
  glUniform3f(glGetUniformLocation(keyProg_, "u_bmin"), bmin_[0], bmin_[1], bmin_[2]);
  glUniform3f(glGetUniformLocation(keyProg_, "u_bext"), bmax_[0] - bmin_[0], bmax_[1] - bmin_[1], bmax_[2] - bmin_[2]);
  glUniform1f(glGetUniformLocation(keyProg_, "u_zmin"), zmin);
  glUniform1f(glGetUniformLocation(keyProg_, "u_zscale"), 65535.f / (zmax - zmin));
  glUniform1f(glGetUniformLocation(keyProg_, "u_margin"), cullMargin);
  glUniform1f(glGetUniformLocation(keyProg_, "u_fy"), v.fy);
  glUniform1f(glGetUniformLocation(keyProg_, "u_lsmin"), lsMin_);
  glUniform1f(glGetUniformLocation(keyProg_, "u_lsrange"), lsRange_);
  glUniform1f(glGetUniformLocation(keyProg_, "u_minPx"), minPixels_);
  glDispatchCompute(groups, 1, 1);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  glUseProgram(scanProg_);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

  glUseProgram(scatterProg_);
  glUniform1ui(glGetUniformLocation(scatterProg_, "u_count"), count_);
  glDispatchCompute(groups, 1, 1);
  glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);
}

void SplatRenderer::draw(const View& v) {
  if (!count_) return;
  glViewport(v.x, v.y, v.width, v.height);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_CULL_FACE);
  // front-to-back "under": destination alpha must start at 0 (clear to 0,0,0,0)
  if (fetchBlend_) {
    glDisable(GL_BLEND);  // the shader blends
  } else {
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ONE_MINUS_DST_ALPHA, GL_ONE);
  }
  glUseProgram(drawProg_);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, dataTex_);
  glUniform1i(glGetUniformLocation(drawProg_, "u_data"), 0);
  glUniformMatrix4fv(glGetUniformLocation(drawProg_, "u_view"), 1, GL_FALSE, v.view);
  glUniformMatrix4fv(glGetUniformLocation(drawProg_, "u_proj"), 1, GL_FALSE, v.proj);
  glUniform2f(glGetUniformLocation(drawProg_, "u_focal"), v.fx, v.fy);
  glUniform2f(glGetUniformLocation(drawProg_, "u_viewport"), float(v.width), float(v.height));
  glUniform1f(glGetUniformLocation(drawProg_, "u_maxRadius"), maxRadius_);
  glUniform3f(glGetUniformLocation(drawProg_, "u_bmin"), bmin_[0], bmin_[1], bmin_[2]);
  glUniform3f(glGetUniformLocation(drawProg_, "u_bext"), bmax_[0] - bmin_[0], bmax_[1] - bmin_[1], bmax_[2] - bmin_[2]);
  glUniform1f(glGetUniformLocation(drawProg_, "u_lsmin"), lsMin_);
  glUniform1f(glGetUniformLocation(drawProg_, "u_lsrange"), lsRange_);
  glBindVertexArray(vao_);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indirectBuf_);
  glDrawArraysIndirect(GL_TRIANGLE_FAN, nullptr);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
  glBindVertexArray(0);
  glDisable(GL_BLEND);
}

void SplatRenderer::drawBackground(const View& v, float r, float g, float b) {
  glViewport(v.x, v.y, v.width, v.height);
  glDisable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ONE_MINUS_DST_ALPHA, GL_ONE);
  glUseProgram(bgProg_);
  glUniform3f(glGetUniformLocation(bgProg_, "u_color"), r, g, b);
  glBindVertexArray(vao_);  // any VAO: the triangle comes from gl_VertexID
  glDisableVertexAttribArray(0);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glEnableVertexAttribArray(0);
  glBindVertexArray(0);
  glDisable(GL_BLEND);
}

}  // namespace splatter

uint32_t splatter::SplatRenderer::lastDrawnCount() {
  if (!indirectBuf_) return 0;
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indirectBuf_);
  uint32_t n = 0;
  if (void* m = glMapBufferRange(GL_DRAW_INDIRECT_BUFFER, 0, 16, GL_MAP_READ_BIT)) {
    n = static_cast<const uint32_t*>(m)[1];
    glUnmapBuffer(GL_DRAW_INDIRECT_BUFFER);
  }
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
  return n;
}

namespace splatter {

void SplatRenderer::prepare(const View* views, int n) {
  if (!count_ || n < 1) return;
  n = std::min(n, 2);
  size_t need = size_t(capacity_) * size_t(n) * 20;
  if (need > preBytes_) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, preBuf_);
    glBufferData(GL_SHADER_STORAGE_BUFFER, std::max<size_t>(need, 20), nullptr, GL_DYNAMIC_COPY);
    preBytes_ = need;
  }
  preViews_ = n;
  float view[32], proj[32], focal[4], vp[4];
  for (int k = 0; k < n; k++) {
    std::memcpy(view + 16 * k, views[k].view, 64);
    std::memcpy(proj + 16 * k, views[k].proj, 64);
    focal[2 * k] = views[k].fx;
    focal[2 * k + 1] = views[k].fy;
    vp[2 * k] = float(views[k].width);
    vp[2 * k + 1] = float(views[k].height);
  }
  GLuint p = prepProg_;
  glUseProgram(p);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, dataTex_);
  glUniform1i(glGetUniformLocation(p, "u_data"), 0);
  glUniform1i(glGetUniformLocation(p, "u_views"), n);
  glUniformMatrix4fv(glGetUniformLocation(p, "u_view[0]"), n, GL_FALSE, view);
  glUniformMatrix4fv(glGetUniformLocation(p, "u_proj[0]"), n, GL_FALSE, proj);
  glUniform2fv(glGetUniformLocation(p, "u_focal[0]"), n, focal);
  glUniform2fv(glGetUniformLocation(p, "u_viewport[0]"), n, vp);
  glUniform1f(glGetUniformLocation(p, "u_maxRadius"), maxRadius_);
  glUniform3f(glGetUniformLocation(p, "u_bmin"), bmin_[0], bmin_[1], bmin_[2]);
  glUniform3f(glGetUniformLocation(p, "u_bext"), bmax_[0] - bmin_[0], bmax_[1] - bmin_[1], bmax_[2] - bmin_[2]);
  glUniform1f(glGetUniformLocation(p, "u_lsmin"), lsMin_);
  glUniform1f(glGetUniformLocation(p, "u_lsrange"), lsRange_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, indirectBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, orderBuf_);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, preBuf_);
  glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, dispatchBuf_);
  glDispatchComputeIndirect(0);
  glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
  glMemoryBarrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
}

void SplatRenderer::drawPrepared(const View& v, int index) {
  if (!count_ || index < 0 || index >= preViews_) return;
  glViewport(v.x, v.y, v.width, v.height);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_CULL_FACE);
  if (fetchBlend_) {
    glDisable(GL_BLEND);
  } else {
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ONE_MINUS_DST_ALPHA, GL_ONE);
  }
  glUseProgram(prepDrawProg_);
  glBindVertexArray(prepVao_);
  glBindBuffer(GL_ARRAY_BUFFER, preBuf_);
  const GLsizei stride = GLsizei(preViews_ * 20);
  const size_t off = size_t(index) * 20;
  glEnableVertexAttribArray(0);
  glVertexAttribIPointer(0, 4, GL_UNSIGNED_INT, stride, reinterpret_cast<const void*>(off));
  glVertexAttribDivisor(0, 1);
  glEnableVertexAttribArray(1);
  glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, stride, reinterpret_cast<const void*>(off + 16));
  glVertexAttribDivisor(1, 1);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, indirectBuf_);
  glDrawArraysIndirect(GL_TRIANGLE_FAN, nullptr);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindVertexArray(0);
  glDisable(GL_BLEND);
}

}  // namespace splatter
