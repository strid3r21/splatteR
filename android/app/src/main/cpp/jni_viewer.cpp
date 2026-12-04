// JNI bridge for the phone viewer (SplatViewerActivity): one SplatRenderer per GL context.
#include <android/log.h>
#include <jni.h>

#include <cmath>
#include <cstring>
#include <string>

#include "splat_renderer.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "splatter", __VA_ARGS__)

using splatter::SplatRenderer;
using splatter::View;

namespace {
std::string lastError;

SplatRenderer* get(jlong h) { return reinterpret_cast<SplatRenderer*>(h); }
}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_splatter_app_NativeSplat_create(JNIEnv*, jclass) {
  auto* r = new SplatRenderer();
  if (!r->init()) {
    lastError = r->error();
    LOGE("renderer init: %s", lastError.c_str());
    delete r;
    return 0;
  }
  return reinterpret_cast<jlong>(r);
}

JNIEXPORT void JNICALL Java_com_splatter_app_NativeSplat_destroy(JNIEnv*, jclass, jlong h) { delete get(h); }

JNIEXPORT jstring JNICALL Java_com_splatter_app_NativeSplat_error(JNIEnv* env, jclass, jlong h) {
  return env->NewStringUTF(h ? get(h)->error().c_str() : lastError.c_str());
}

// data: a direct ByteBuffer holding one SV16 frame
JNIEXPORT jboolean JNICALL Java_com_splatter_app_NativeSplat_load(JNIEnv* env, jclass, jlong h, jobject data,
                                                                     jint size, jfloat lsMin, jfloat lsRange) {
  auto* bytes = static_cast<const uint8_t*>(env->GetDirectBufferAddress(data));
  if (!bytes) return JNI_FALSE;
  return get(h)->load(bytes, size_t(size), lsMin, lsRange) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_com_splatter_app_NativeSplat_count(JNIEnv*, jclass, jlong h) {
  return jint(get(h)->splatCount());
}

// bounds: float[6] (min xyz, max xyz)
JNIEXPORT void JNICALL Java_com_splatter_app_NativeSplat_bounds(JNIEnv* env, jclass, jlong h, jfloatArray out) {
  float b[6];
  std::memcpy(b, get(h)->boundsMin(), 12);
  std::memcpy(b + 3, get(h)->boundsMax(), 12);
  env->SetFloatArrayRegion(out, 0, 6, b);
}

// One full frame into the current framebuffer: view = world -> OpenCV camera (column-major),
// fy = focal length in pixels; background colour fills the rest.
JNIEXPORT void JNICALL Java_com_splatter_app_NativeSplat_render(JNIEnv* env, jclass, jlong h, jfloatArray viewArr,
                                                                  jint w, jint hgt, jfloat fy, jfloat bgR, jfloat bgG,
                                                                  jfloat bgB) {
  View v{};
  env->GetFloatArrayRegion(viewArr, 0, 16, v.view);
  float fx = fy, nr = 0.02f, fr = 1000.f;
  float p[16] = {2 * fx / w, 0, 0, 0, 0, -2 * fy / hgt, 0, 0, 0, 0, (fr + nr) / (fr - nr), 1,
                 0, 0, -2 * fr * nr / (fr - nr), 0};
  std::memcpy(v.proj, p, sizeof(p));
  v.fx = fx;
  v.fy = fy;
  v.width = w;
  v.height = hgt;
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glViewport(0, 0, w, hgt);
  glClearColor(0, 0, 0, 0);
  glClear(GL_COLOR_BUFFER_BIT);
  auto* r = get(h);
  r->sort(v);
  r->draw(v);
  r->drawBackground(v, bgR, bgG, bgB);
}

}  // extern "C"
