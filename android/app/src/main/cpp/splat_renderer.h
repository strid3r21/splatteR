// Native Gaussian-splat renderer (OpenGL ES 3.2) shared by the phone viewer and the
// Quest (OpenXR) viewer. Same SV16 data and splat shader as the web player, but the
// back-to-front order is computed on the GPU every frame (compute shaders), so moving
// around never waits for a CPU sort and nothing has to be thinned out.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <GLES3/gl32.h>

namespace splatter {

// One view to draw. Matrices are column-major. `view` maps world to the OpenCV camera
// (+x right, +y down, +z forward); `proj` maps that camera to clip space (+y up).
struct View {
  float view[16];
  float proj[16];
  float fx, fy;            // focal length in pixels of this viewport
  int x, y, width, height; // viewport in framebuffer pixels
};

class SplatRenderer {
 public:
  SplatRenderer() = default;
  ~SplatRenderer();
  SplatRenderer(const SplatRenderer&) = delete;
  SplatRenderer& operator=(const SplatRenderer&) = delete;

  // Needs a current GLES 3.2 (or 3.1 + texture buffer) context. False + error() on failure.
  /** allowFetch: blend with framebuffer fetch when the GPU has it (faster on tilers) */
  bool init(bool allowFetch = true);
  /** largest splat radius on screen, in pixels (VR keeps it smaller: frame time) */
  void setMaxRadius(float px) { maxRadius_ = px; }
  /** level of detail: the sort skips splats smaller than this many pixels (times opacity) */
  void setMinPixels(float px) { minPixels_ = px; }
  float minPixels() const { return minPixels_; }
  /** splats the last sort kept (reads back from the GPU: a stall, for occasional logging) */
  uint32_t lastDrawnCount();
  // Upload one SV16 frame (header + 16-byte splats). `logScaleMin/Range` as in the file's
  // manifest (photo splats: -10 / 13).
  bool load(const uint8_t* data, size_t size, float logScaleMin = -10.f, float logScaleRange = 13.f);

  // Lower level, for video: make room for `n` splats, write 16-byte splats starting at
  // index `first`, then say how many are live and their shared quantisation box.
  bool reserve(uint32_t n);
  void upload(const uint8_t* splats, uint32_t first, uint32_t n);
  void setFrame(uint32_t count, const float* bmin, const float* bmax, float logScaleMin, float logScaleRange);
  bool usesFetchBlend() const { return fetchBlend_; }

  // Order the splats for `sortView` (a center view; for stereo pass a frustum that covers
  // both eyes via `cullMargin`), then draw them for each of `views`.
  void sort(const View& sortView, float cullMargin = 1.2f);
  void draw(const View& v);
  // Faster stereo / one-eye path: after sort(), work out every visible splat's screen
  // footprint once per view (up to 2), then draw view `index` from that.
  void prepare(const View* views, int n);
  void drawPrepared(const View& v, int index);
  // Fill what the splats left uncovered with a background colour (call after draw()).
  void drawBackground(const View& v, float r, float g, float b);

  uint32_t splatCount() const { return count_; }
  const float* boundsMin() const { return bmin_; }
  const float* boundsMax() const { return bmax_; }
  const std::string& error() const { return error_; }

 private:
  GLuint compileProgram(const char* vs, const char* fs);
  GLuint compileCompute(const char* cs);

  std::string error_;
  GLuint bgProg_ = 0;
  GLuint drawProg_ = 0, keyProg_ = 0, scanProg_ = 0, scatterProg_ = 0;
  GLuint dataTex_ = 0;      // RGBA32UI: one texel per splat (as in the web player)
  GLuint keyBuf_ = 0;       // per splat depth key (0xFFFFFFFF = culled)
  GLuint histBuf_ = 0;      // 65536 bins: counts, then running offsets
  GLuint orderBuf_ = 0;     // sorted splat indices (also the instanced vertex attribute)
  GLuint indirectBuf_ = 0;  // DrawArraysIndirectCommand, instanceCount = visible splats
  GLuint vao_ = 0;
  GLuint prepProg_ = 0, prepDrawProg_ = 0;
  GLuint dispatchBuf_ = 0;  // prepare pass work groups (written by the scan)
  GLuint preBuf_ = 0;       // per visible splat per view: ndc, two axes, colour (20 bytes)
  GLuint prepVao_ = 0;
  size_t preBytes_ = 0;
  int preViews_ = 0;
  uint32_t count_ = 0;
  uint32_t capacity_ = 0;
  bool fetchBlend_ = false;
  float maxRadius_ = 1024.f;
  float minPixels_ = 0.f;
  int texRows_ = 0;
  float bmin_[3] = {0, 0, 0}, bmax_[3] = {0, 0, 0};
  float lsMin_ = -10.f, lsRange_ = 13.f;
};

}  // namespace splatter
