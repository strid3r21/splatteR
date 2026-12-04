// Desktop check for the native splat renderer: renders SV16 splats offscreen with EGL
// (Mesa, surfaceless) and writes a PPM. Not part of the app build.
//
//   native-test/run.sh                 synthetic depth-order test (red behind blue, and reversed)
//   native-test/run.sh scene.sv16      render a real splat from its start camera
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <iterator>
#include <vector>

#include "../app/src/main/cpp/splat_renderer.h"

using splatter::SplatRenderer;
using splatter::View;

static bool initEgl() {
  auto getDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
  EGLDisplay dpy = getDisplay ? getDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr)
                              : eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (!eglInitialize(dpy, nullptr, nullptr)) return false;
  eglBindAPI(EGL_OPENGL_ES_API);
  const EGLint cfgAttr[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
  EGLConfig cfg;
  EGLint n = 0;
  eglChooseConfig(dpy, cfgAttr, &cfg, 1, &n);
  const EGLint ctxAttr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
  EGLContext ctx = eglCreateContext(dpy, n ? cfg : nullptr, EGL_NO_CONTEXT, ctxAttr);
  if (ctx == EGL_NO_CONTEXT) return false;
  return eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx);
}

// look-at in the OpenCV convention (+y down, +z forward)
static void lookAt(const float eye[3], const float at[3], const float up[3], float* m) {
  float f[3] = {at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]};
  float l = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
  for (float& x : f) x /= l;
  // right = f x up(down-negated): for +y down, right = cross(f, -up)... use down = -up
  float d[3] = {-up[0], -up[1], -up[2]};
  float r[3] = {d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]};
  // r = down x forward gives +x right for a camera looking along f with y down
  l = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
  for (float& x : r) x /= l;
  float u[3] = {f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]};  // down
  const float* rows[3] = {r, u, f};
  for (int i = 0; i < 3; i++) {
    m[i] = rows[i][0];
    m[4 + i] = rows[i][1];
    m[8 + i] = rows[i][2];
    m[12 + i] = -(rows[i][0] * eye[0] + rows[i][1] * eye[1] + rows[i][2] * eye[2]);
  }
  m[3] = m[7] = m[11] = 0;
  m[15] = 1;
}

static View makeView(const float eye[3], const float at[3], int w, int h, float fovY) {
  View v{};
  const float up[3] = {0, -1, 0};  // scenes are stored with +y down
  lookAt(eye, at, up, v.view);
  float fy = 0.5f * h / std::tan(0.5f * fovY), fx = fy, nr = 0.02f, fr = 1000.f;
  float p[16] = {2 * fx / w, 0, 0, 0, 0, -2 * fy / h, 0, 0, 0, 0, (fr + nr) / (fr - nr), 1, 0, 0, -2 * fr * nr / (fr - nr), 0};
  std::memcpy(v.proj, p, sizeof(p));
  v.fx = fx;
  v.fy = fy;
  v.width = w;
  v.height = h;
  return v;
}

// Two overlapping discs of splats: red at z = 0, blue at z = 1
static std::vector<uint8_t> syntheticScene() {
  std::vector<std::array<float, 3>> pts;
  std::vector<uint32_t> rgba;
  for (int disc = 0; disc < 2; disc++)
    for (int i = 0; i < 20000; i++) {
      float a = i * 2.39996f, r = 0.5f * std::sqrt(i / 20000.f);
      pts.push_back({r * std::cos(a) + (disc ? 0.15f : -0.15f), r * std::sin(a), disc ? 1.f : 0.f});
      rgba.push_back(disc ? 0xF0FF2020u : 0xF02020FFu);  // ABGR bytes: r,g,b,a
    }
  float bmin[3] = {-1, -1, -0.5f}, bmax[3] = {1, 1, 1.5f};
  uint32_t n = uint32_t(pts.size());
  std::vector<uint8_t> out(32 + 16 * size_t(n));
  std::memcpy(out.data(), "SV16", 4);
  std::memcpy(out.data() + 4, &n, 4);
  std::memcpy(out.data() + 8, bmin, 12);
  std::memcpy(out.data() + 20, bmax, 12);
  // log-scale byte for scale 0.02: (ln 0.02 + 10) / 13 * 255
  uint8_t ls = uint8_t(std::lround((std::log(0.02f) + 10.f) / 13.f * 255.f));
  for (uint32_t i = 0; i < n; i++) {
    uint8_t* s = out.data() + 32 + 16 * size_t(i);
    uint16_t q[3];
    for (int k = 0; k < 3; k++) q[k] = uint16_t(std::lround((pts[i][k] - bmin[k]) / (bmax[k] - bmin[k]) * 65535.f));
    std::memcpy(s, q, 6);
    s[6] = s[7] = s[8] = ls;
    s[9] = s[10] = s[11] = 0;  // identity rotation
    std::memcpy(s + 12, &rgba[i], 4);
  }
  return out;
}

static std::vector<uint8_t> renderPpm(SplatRenderer& r, const View& v, const char* path, double* ms) {
  GLuint fbo, tex;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, v.width, v.height);
  glGenFramebuffers(1, &fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
  auto t0 = std::chrono::steady_clock::now();
  glClearColor(0, 0, 0, 0);
  glClear(GL_COLOR_BUFFER_BIT);
  r.sort(v);
  if (std::getenv("PREPARED")) {
    r.prepare(&v, 1);
    r.drawPrepared(v, 0);
  } else {
    r.draw(v);
  }
  r.drawBackground(v, 0.04f, 0.05f, 0.08f);
  std::vector<uint8_t> px(size_t(v.width) * v.height * 4);
  glReadPixels(0, 0, v.width, v.height, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
  *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::ofstream f(path, std::ios::binary);
  f << "P6\n" << v.width << " " << v.height << "\n255\n";
  for (int y = v.height - 1; y >= 0; y--)
    for (int x = 0; x < v.width; x++) f.write((const char*)&px[(size_t(y) * v.width + x) * 4], 3);
  glDeleteFramebuffers(1, &fbo);
  glDeleteTextures(1, &tex);
  return px;
}

int main(int argc, char** argv) {
  if (!initEgl()) {
    std::fprintf(stderr, "EGL init failed\n");
    return 1;
  }
  std::printf("GL: %s / %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
  SplatRenderer r;
  if (!r.init()) {
    std::fprintf(stderr, "init: %s\n", r.error().c_str());
    return 1;
  }
  std::printf("framebuffer-fetch blending: %s\n", r.usesFetchBlend() ? "yes" : "no");
  double ms;
  if (argc < 2) {
    auto scene = syntheticScene();
    if (!r.load(scene.data(), scene.size())) {
      std::fprintf(stderr, "load: %s\n", r.error().c_str());
      return 1;
    }
    const float at[3] = {0, 0, 0.5f};
    const float front[3] = {0, 0, -2.f}, back[3] = {0, 0, 3.f};
    int fails = 0;
    for (int side = 0; side < 2; side++) {
      View v = makeView(side ? back : front, at, 320, 240, 1.0f);
      auto px = renderPpm(r, v, side ? "order_back.ppm" : "order_front.ppm", &ms);
      // the overlap is at the image centre: the nearer disc's colour must win
      const uint8_t* c = &px[(size_t(120) * 320 + 160) * 4];
      bool redWins = c[0] > c[2];
      bool expectRed = side == 0;  // from the front (z = -2) red (z = 0) is nearer
      std::printf("%s view: centre rgb=%d,%d,%d -> %s in front (%s) %.1f ms\n", side ? "back" : "front", c[0], c[1],
                  c[2], redWins ? "red" : "blue", redWins == expectRed ? "OK" : "WRONG", ms);
      fails += redWins != expectRed;
    }
    return fails ? 2 : 0;
  }
  std::ifstream f(argv[1], std::ios::binary);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), {});
  if (std::getenv("SPLIT_UPLOAD")) {
    // video path: reserve, then upload in two pieces split at an odd index (mid-row)
    uint32_t n;
    float bmin[3], bmax[3];
    std::memcpy(&n, data.data() + 4, 4);
    std::memcpy(bmin, data.data() + 8, 12);
    std::memcpy(bmax, data.data() + 20, 12);
    uint32_t cut = 12345;
    r.reserve(n);
    r.upload(data.data() + 32, 0, cut);
    r.upload(data.data() + 32 + size_t(cut) * 16, cut, n - cut);
    r.setFrame(n, bmin, bmax, -10.f, 13.f);
  } else if (!r.load(data.data(), data.size())) {
    std::fprintf(stderr, "load: %s\n", r.error().c_str());
    return 1;
  }
  std::printf("%u splats\n", r.splatCount());
  // optional camera: scene.sv16 ex ey ez ax ay az
  float eye[3] = {0, 0, 0}, at[3] = {0, 0, 2};
  if (argc >= 8)
    for (int k = 0; k < 3; k++) {
      eye[k] = std::stof(argv[2 + k]);
      at[k] = std::stof(argv[5 + k]);
    }
  View v = makeView(eye, at, 960, 720, 0.9f);
  renderPpm(r, v, "scene.ppm", &ms);
  std::printf("scene rendered in %.1f ms (software GL)\n", ms);
  return 0;
}
