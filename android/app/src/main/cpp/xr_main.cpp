// Quest viewer: photo splats and 3D videos in an OpenXR immersive session, drawn by the
// same GPU-sorted renderer as the phone viewer. The 2D app downloads everything first and
// hands it over (nativeSetPhoto / nativeSetVideo); sound plays on the Java side, kept in
// step through onNativeAudio().
//
// Controls (Touch controllers), both modes:
//   left stick       move (where you look, level)     right stick ↑/↓  up / down
//   A or X           back to the start view           B or Y           leave VR
// Photos:   right stick ←/→ snap turn 30°,  right trigger next splat,  left trigger previous
// Videos:   right trigger play / pause,  right stick ←/→ scrub,  right stick click sound on/off
//
// Speed: the eye buffers start a little below the runtime's recommended size and shrink or
// grow with the frame rate, and fixed foveated rendering (XR_FB_foveation) is used when the
// runtime has it.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#include <android/log.h>
#include <android_native_app_glue.h>
#include <jni.h>

#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <ctime>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "splat_renderer.h"

// Logs also go to files/xr-log.txt: on Quest an app can't read the log of a run that froze
// or crashed, so the next start copies this file into Download/splatter2-log.txt.
static FILE* gLogFile = nullptr;
static void xrLog(int prio, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void xrLog(int prio, const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  __android_log_write(prio, "splatter-xr", buf);
  if (gLogFile) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    localtime_r(&ts.tv_sec, &tm);
    fprintf(gLogFile, "%02d:%02d:%02d.%03ld %s %s\n", tm.tm_hour, tm.tm_min, tm.tm_sec, ts.tv_nsec / 1000000,
            prio >= ANDROID_LOG_ERROR ? "E" : "I", buf);
    fflush(gLogFile);
  }
}
#define LOGI(...) xrLog(ANDROID_LOG_INFO, __VA_ARGS__)
#define LOGE(...) xrLog(ANDROID_LOG_ERROR, __VA_ARGS__)

#ifndef GL_FRAMEBUFFER_SRGB_EXT
#define GL_FRAMEBUFFER_SRGB_EXT 0x8DB9
#endif

using splatter::SplatRenderer;
using splatter::View;

// ---------------------------------------------------------------- scene hand-over (Java -> native)

namespace {

struct FrameRef {
  const uint8_t* data = nullptr;  // SV16 file (header + splats), lives in a Java direct buffer
  size_t size = 0;
};

struct SceneData {
  bool video = false;
  std::vector<uint8_t> photo;      // photo: a copy of the SV16
  std::vector<FrameRef> frames;    // video frames
  FrameRef staticPart;             // video: static scene under every frame (optional)
  std::vector<jobject> refs;       // global refs keeping the Java buffers alive
  float fps = 24, lsMin = -10, lsRange = 13;
  bool hasAudio = false;
  float camera[9] = {0, 0, -0.5f, 0, 0, 2.5f, 0, -1, 0};  // start position, look-at, up
  bool hasPin = false;
  float pin[16];  // where the user placed this scene last time, in the room (STAGE) space
};

std::mutex gMutex;
SceneData gScene;
int gGeneration = 0;
JavaVM* gVm = nullptr;
jclass gActivityClass = nullptr;
jmethodID gOnStep = nullptr, gOnAudio = nullptr, gOnPlacement = nullptr, gOnPassthrough = nullptr;
bool gPassthroughPref = false;  // passthrough (your room around the splat) on at start

void rememberJava(JNIEnv* env) {
  if (gActivityClass) return;
  env->GetJavaVM(&gVm);
  jclass c = env->FindClass("com/splatter/app/SplatXrActivity");
  gActivityClass = static_cast<jclass>(env->NewGlobalRef(c));
  gOnStep = env->GetStaticMethodID(gActivityClass, "onNativeStep", "(I)V");
  gOnAudio = env->GetStaticMethodID(gActivityClass, "onNativeAudio", "(ZFZ)V");
  gOnPlacement = env->GetStaticMethodID(gActivityClass, "onNativePlacement", "([F)V");
  gOnPassthrough = env->GetStaticMethodID(gActivityClass, "onNativePassthrough", "(Z)V");
}

void readPin(JNIEnv* env, jfloatArray pin, SceneData& s) {
  s.hasPin = pin && env->GetArrayLength(pin) == 16;
  if (s.hasPin) env->GetFloatArrayRegion(pin, 0, 16, s.pin);
}

void releaseRefs(JNIEnv* env, SceneData& s) {
  for (jobject r : s.refs) env->DeleteGlobalRef(r);
  s.refs.clear();
}

}  // namespace

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeSetPhoto(JNIEnv* env, jclass,
                                                                                       jobject buf, jint size,
                                                                                       jfloatArray camera,
                                                                                       jfloatArray pin) {
  rememberJava(env);
  std::lock_guard<std::mutex> lock(gMutex);
  releaseRefs(env, gScene);
  gScene = SceneData();
  auto* p = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buf));
  gScene.photo.assign(p, p + size);
  if (camera && env->GetArrayLength(camera) == 9) env->GetFloatArrayRegion(camera, 0, 9, gScene.camera);
  readPin(env, pin, gScene);
  gGeneration++;
}

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeSetPassthrough(JNIEnv*, jclass,
                                                                                             jboolean on) {
  gPassthroughPref = on;
}

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeClear(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lock(gMutex);
  releaseRefs(env, gScene);
  gScene = SceneData();
}

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeSetVideo(
    JNIEnv* env, jclass, jobjectArray frames, jobject staticBuf, jfloat fps, jfloat lsMin, jfloat lsRange,
    jfloatArray camera, jboolean hasAudio, jfloatArray pin) {
  rememberJava(env);
  std::lock_guard<std::mutex> lock(gMutex);
  releaseRefs(env, gScene);
  gScene = SceneData();
  gScene.video = true;
  gScene.fps = fps > 0 ? fps : 24;
  gScene.lsMin = lsMin;
  gScene.lsRange = lsRange;
  gScene.hasAudio = hasAudio;
  auto keep = [&](jobject b) -> FrameRef {
    FrameRef f;
    if (!b) return f;
    jobject g = env->NewGlobalRef(b);
    gScene.refs.push_back(g);
    f.data = static_cast<const uint8_t*>(env->GetDirectBufferAddress(g));
    f.size = size_t(env->GetDirectBufferCapacity(g));
    return f;
  };
  jsize n = env->GetArrayLength(frames);
  for (jsize i = 0; i < n; i++) {
    jobject b = env->GetObjectArrayElement(frames, i);
    gScene.frames.push_back(keep(b));
    env->DeleteLocalRef(b);
  }
  gScene.staticPart = keep(staticBuf);
  if (camera && env->GetArrayLength(camera) == 9) env->GetFloatArrayRegion(camera, 0, 9, gScene.camera);
  readPin(env, pin, gScene);
  gGeneration++;
}

// ---------------------------------------------------------------- small maths (column-major)

namespace {

struct Mat4 {
  float m[16];
};

Mat4 identity() {
  Mat4 r{};
  r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1;
  return r;
}

Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 r{};
  for (int c = 0; c < 4; c++)
    for (int row = 0; row < 4; row++) {
      float s = 0;
      for (int k = 0; k < 4; k++) s += a.m[k * 4 + row] * b.m[c * 4 + k];
      r.m[c * 4 + row] = s;
    }
  return r;
}

Mat4 translation(float x, float y, float z) {
  Mat4 r = identity();
  r.m[12] = x;
  r.m[13] = y;
  r.m[14] = z;
  return r;
}

Mat4 rotationY(float a) {
  Mat4 r = identity();
  r.m[0] = std::cos(a);
  r.m[2] = -std::sin(a);
  r.m[8] = std::sin(a);
  r.m[10] = std::cos(a);
  return r;
}

Mat4 fromPose(const XrPosef& p) {
  const float x = p.orientation.x, y = p.orientation.y, z = p.orientation.z, w = p.orientation.w;
  Mat4 r = identity();
  r.m[0] = 1 - 2 * (y * y + z * z);
  r.m[1] = 2 * (x * y + w * z);
  r.m[2] = 2 * (x * z - w * y);
  r.m[4] = 2 * (x * y - w * z);
  r.m[5] = 1 - 2 * (x * x + z * z);
  r.m[6] = 2 * (y * z + w * x);
  r.m[8] = 2 * (x * z + w * y);
  r.m[9] = 2 * (y * z - w * x);
  r.m[10] = 1 - 2 * (x * x + y * y);
  r.m[12] = p.position.x;
  r.m[13] = p.position.y;
  r.m[14] = p.position.z;
  return r;
}

Mat4 invertRigid(const Mat4& a) {
  Mat4 r = identity();
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) r.m[j * 4 + i] = a.m[i * 4 + j];
  for (int i = 0; i < 3; i++) r.m[12 + i] = -(r.m[i] * a.m[12] + r.m[4 + i] * a.m[13] + r.m[8 + i] * a.m[14]);
  return r;
}

// OpenXR asymmetric frustum -> GL projection (clip z in -1..1)
Mat4 projection(const XrFovf& fov, float nearZ, float farZ) {
  const float l = std::tan(fov.angleLeft), r = std::tan(fov.angleRight);
  const float d = std::tan(fov.angleDown), u = std::tan(fov.angleUp);
  const float w = r - l, h = u - d;
  Mat4 p{};
  p.m[0] = 2 / w;
  p.m[5] = 2 / h;
  p.m[8] = (r + l) / w;
  p.m[9] = (u + d) / h;
  p.m[10] = -(farZ + nearZ) / (farZ - nearZ);
  p.m[11] = -1;
  p.m[14] = -2 * farZ * nearZ / (farZ - nearZ);
  return p;
}

// OpenGL eye (y up, -z forward) <-> OpenCV camera (y down, +z forward)
const Mat4 kFlipYZ = {{1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1}};

void norm3(float* v) {
  float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (l > 0)
    for (int i = 0; i < 3; i++) v[i] /= l;
}

// Scene -> "start pose" frame: the scene's start camera at the origin, level, looking down -z
// (the web viewer's vrPlacement()).
Mat4 scenePlacement(const float* cam) {
  const float* pos = cam;
  float u[3] = {cam[6], cam[7], cam[8]};
  norm3(u);
  float f[3] = {cam[3] - pos[0], cam[4] - pos[1], cam[5] - pos[2]};
  norm3(f);
  float fu = f[0] * u[0] + f[1] * u[1] + f[2] * u[2];
  for (int i = 0; i < 3; i++) f[i] -= u[i] * fu;
  norm3(f);
  float r[3] = {f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]};
  const float* rows[3] = {r, u, f};
  Mat4 m = identity();
  for (int row = 0; row < 3; row++) {
    float s = row == 2 ? -1.f : 1.f;  // third row is -forward
    for (int c = 0; c < 3; c++) m.m[c * 4 + row] = s * rows[row][c];
    m.m[12 + row] = -s * (rows[row][0] * pos[0] + rows[row][1] * pos[1] + rows[row][2] * pos[2]);
  }
  return m;
}

// ---------------------------------------------------------------- video progress bar (no text)

const char* kHudVs = R"(#version 310 es
uniform mat4 u_mvp;
void main() {
  vec2 p = vec2(gl_VertexID == 1 || gl_VertexID == 2 ? 0.5 : -0.5, gl_VertexID >= 2 ? 0.5 : -0.5);
  gl_Position = u_mvp * vec4(p, 0.0, 1.0);
}
)";
const char* kHudFs = R"(#version 310 es
precision mediump float;
uniform vec4 u_color;
out vec4 fragColor;
void main() { fragColor = u_color; }
)";

GLuint buildHudProgram() {
  auto sh = [](GLenum t, const char* src) {
    GLuint s = glCreateShader(t);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    return s;
  };
  GLuint v = sh(GL_VERTEX_SHADER, kHudVs), f = sh(GL_FRAGMENT_SHADER, kHudFs);
  GLuint p = glCreateProgram();
  glAttachShader(p, v);
  glAttachShader(p, f);
  glLinkProgram(p);
  glDeleteShader(v);
  glDeleteShader(f);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  return ok ? p : 0;
}

// ---------------------------------------------------------------- app state

struct Swapchain {
  XrSwapchain handle = XR_NULL_HANDLE;
  int width = 0, height = 0;
  std::vector<XrSwapchainImageOpenGLESKHR> images;
  std::vector<GLuint> fbos;
};

struct App {
  android_app* android = nullptr;
  bool quit = false;

  XrInstance instance = XR_NULL_HANDLE;
  XrSystemId system = XR_NULL_SYSTEM_ID;
  XrSession session = XR_NULL_HANDLE;
  XrSpace localSpace = XR_NULL_HANDLE;
  XrSpace viewSpace = XR_NULL_HANDLE;
  XrSessionState state = XR_SESSION_STATE_UNKNOWN;
  bool running = false;
  Swapchain eyes[2];
  std::vector<XrViewConfigurationView> viewConfigs;
  bool hasFoveation = false;
  XrFoveationProfileFB foveation = XR_NULL_HANDLE;

  XrActionSet actionSet = XR_NULL_HANDLE;
  XrAction leftStick = XR_NULL_HANDLE, rightStick = XR_NULL_HANDLE;
  XrAction resetAction = XR_NULL_HANDLE, exitAction = XR_NULL_HANDLE;
  XrAction rightTrigger = XR_NULL_HANDLE, leftTrigger = XR_NULL_HANDLE, soundAction = XR_NULL_HANDLE;
  XrAction modeAction = XR_NULL_HANDLE;
  // mixed reality: passthrough + grab to place (grips), pinned in the room
  XrAction passthroughAction = XR_NULL_HANDLE, leftGrip = XR_NULL_HANDLE, rightGrip = XR_NULL_HANDLE;
  XrAction leftPose = XR_NULL_HANDLE, rightPose = XR_NULL_HANDLE;
  XrSpace leftHand = XR_NULL_HANDLE, rightHand = XR_NULL_HANDLE, stageSpace = XR_NULL_HANDLE;
  bool hasPassthrough = false, mr = false;
  XrPassthroughFB passthrough = XR_NULL_HANDLE;
  XrPassthroughLayerFB passthroughLayer = XR_NULL_HANDLE;
  int grabMode = 0;  // 0 none, 1 left hand, 2 right hand, 3 both
  Mat4 grabStart;
  float grabPos0[3] = {0, 0, 0}, grabYaw0 = 0, grabDist0 = 1;
  bool hasPin = false;
  float pin[16];
  XrTime displayTime = 0;
  float grabLift = 0;            // while holding: sticks raise / lower the splat
  bool hasLow = false;
  float lowPoint[3] = {0, 0, 0};  // the photo's lowest solid point (scene coords): "on the floor"
  bool moveDirty = false;
  double movedAt = 0;

  EGLDisplay display = EGL_NO_DISPLAY;
  EGLConfig config = nullptr;
  EGLContext context = EGL_NO_CONTEXT;
  EGLSurface surface = EGL_NO_SURFACE;
  bool srgbWriteControl = false;
  GLuint hudProg = 0, hudVao = 0;

  SplatRenderer renderer;
  bool loaded = false;
  int generation = -1;
  Mat4 placement = identity();  // scene -> local space
  bool placed = false;
  bool turnArmed = true;
  float camera[9] = {0, 0, -0.5f, 0, 0, 2.5f, 0, -1, 0};

  // video playback
  bool video = false;
  int frameCount = 0;
  float fps = 24;
  bool hasAudio = false;
  uint32_t staticCount = 0;
  float staticMin[3] = {0, 0, 0}, staticMax[3] = {0, 0, 0};
  float lsMin = -10, lsRange = 13;
  int shownFrame = -1;
  bool playing = true;
  double playStart = 0;   // seconds (display clock) when frame `startFrame` was shown
  double startFrame = 0;
  bool muted = true;      // like the web player: sound off until asked for
  double lastAudioSync = -1;
  bool audioDirty = true;

  // progress bar
  double hudUntil = 0;
  bool hudPlaced = false;
  Mat4 hudModel = identity();

  // dynamic resolution
  float scale = 0.7f;
  XrTime lastDisplayTime = 0;
  int frameWindow = 0, missedInWindow = 0;
  bool detailMode = true;  // left stick click: detail (~36 fps) <-> smooth (72 fps)
  int step = 0;
  double windowStart = 0, lastStepUp = -1e9, upWait = 15.0;
  int badWindows = 0, calmWindows = 0;

  // diagnostics (xr-log.txt)
  long frameNo = 0;
  double statStart = 0, waitSum = 0;
  int statFrames = 0;
  // GPU time per stage (sort, left eye, right eye): timer queries, read 4 frames later
  bool gpuTimers = false;
  GLuint queries[4][3] = {};
  bool queryUsed[4][3] = {};
  double gpuSum[3] = {0, 0, 0};
  int gpuSamples[3] = {0, 0, 0};
};

constexpr GLenum kTimeElapsed = 0x88BF;  // GL_TIME_ELAPSED_EXT

void gpuBegin(App& app, int stage) {
  if (!app.gpuTimers) return;
  int slot = int(app.frameNo % 4);
  GLuint q = app.queries[slot][stage];
  if (app.queryUsed[slot][stage]) {  // collect the result from 4 frames ago
    GLuint ready = 0;
    glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, &ready);
    if (ready) {
      GLuint ns = 0;
      glGetQueryObjectuiv(q, GL_QUERY_RESULT, &ns);
      app.gpuSum[stage] += ns * 1e-6;
      app.gpuSamples[stage]++;
    }
  }
  glBeginQuery(kTimeElapsed, q);
  app.queryUsed[slot][stage] = true;
}

void gpuEnd(App& app) {
  if (app.gpuTimers) glEndQuery(kTimeElapsed);
}

double monoSeconds() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) + ts.tv_nsec * 1e-9;
}

#define XR_CHECK(call)                                     \
  do {                                                     \
    XrResult _r = (call);                                  \
    if (XR_FAILED(_r)) {                                   \
      LOGE("%s failed: %d (line %d)", #call, _r, __LINE__); \
      return false;                                        \
    }                                                      \
  } while (0)

void onAppCmd(android_app* a, int32_t cmd) {
  auto* app = static_cast<App*>(a->userData);
  if (cmd == APP_CMD_DESTROY) app->quit = true;
}

JNIEnv* threadEnv(App& app) {
  JNIEnv* env = nullptr;
  app.android->activity->vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  return env;
}

bool initEgl(App& app) {
  app.display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  eglInitialize(app.display, nullptr, nullptr);
  const EGLint cfgAttr[] = {EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR, EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
  EGLint n = 0;
  if (!eglChooseConfig(app.display, cfgAttr, &app.config, 1, &n) || n == 0) return false;
  const EGLint ctxAttr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
  app.context = eglCreateContext(app.display, app.config, EGL_NO_CONTEXT, ctxAttr);
  if (app.context == EGL_NO_CONTEXT) return false;
  const EGLint pbAttr[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
  app.surface = eglCreatePbufferSurface(app.display, app.config, pbAttr);
  if (!eglMakeCurrent(app.display, app.surface, app.surface, app.context)) return false;
  const char* ext = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
  app.srgbWriteControl = ext && std::strstr(ext, "GL_EXT_sRGB_write_control");
  return true;
}

bool instanceHas(const std::vector<XrExtensionProperties>& exts, const char* name) {
  for (auto& e : exts)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}

bool initXr(App& app) {
  PFN_xrInitializeLoaderKHR initLoader = nullptr;
  xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR", reinterpret_cast<PFN_xrVoidFunction*>(&initLoader));
  if (initLoader) {
    XrLoaderInitInfoAndroidKHR li{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
    li.applicationVM = app.android->activity->vm;
    li.applicationContext = app.android->activity->clazz;
    initLoader(reinterpret_cast<XrLoaderInitInfoBaseHeaderKHR*>(&li));
  }

  uint32_t nExt = 0;
  xrEnumerateInstanceExtensionProperties(nullptr, 0, &nExt, nullptr);
  std::vector<XrExtensionProperties> available(nExt, {XR_TYPE_EXTENSION_PROPERTIES});
  xrEnumerateInstanceExtensionProperties(nullptr, nExt, &nExt, available.data());
  std::vector<const char*> exts = {XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME, XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
  app.hasFoveation = instanceHas(available, XR_FB_SWAPCHAIN_UPDATE_STATE_EXTENSION_NAME) &&
                     instanceHas(available, XR_FB_FOVEATION_EXTENSION_NAME) &&
                     instanceHas(available, XR_FB_FOVEATION_CONFIGURATION_EXTENSION_NAME);
  app.hasPassthrough = instanceHas(available, XR_FB_PASSTHROUGH_EXTENSION_NAME);
  if (app.hasPassthrough) exts.push_back(XR_FB_PASSTHROUGH_EXTENSION_NAME);
  if (app.hasFoveation) {
    exts.push_back(XR_FB_SWAPCHAIN_UPDATE_STATE_EXTENSION_NAME);
    exts.push_back(XR_FB_FOVEATION_EXTENSION_NAME);
    exts.push_back(XR_FB_FOVEATION_CONFIGURATION_EXTENSION_NAME);
  }

  XrInstanceCreateInfoAndroidKHR android{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
  android.applicationVM = app.android->activity->vm;
  android.applicationActivity = app.android->activity->clazz;
  XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
  ci.next = &android;
  std::strcpy(ci.applicationInfo.applicationName, "Splatter2");
  ci.applicationInfo.applicationVersion = 1;
  std::strcpy(ci.applicationInfo.engineName, "splatter");
  ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;
  ci.enabledExtensionCount = uint32_t(exts.size());
  ci.enabledExtensionNames = exts.data();
  XR_CHECK(xrCreateInstance(&ci, &app.instance));

  XrSystemGetInfo sgi{XR_TYPE_SYSTEM_GET_INFO};
  sgi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
  XR_CHECK(xrGetSystem(app.instance, &sgi, &app.system));

  PFN_xrGetOpenGLESGraphicsRequirementsKHR getReq = nullptr;
  XR_CHECK(xrGetInstanceProcAddr(app.instance, "xrGetOpenGLESGraphicsRequirementsKHR",
                                 reinterpret_cast<PFN_xrVoidFunction*>(&getReq)));
  XrGraphicsRequirementsOpenGLESKHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
  XR_CHECK(getReq(app.instance, app.system, &req));

  if (!initEgl(app)) {
    LOGE("EGL / GLES 3.2 setup failed");
    return false;
  }

  XrGraphicsBindingOpenGLESAndroidKHR gb{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
  gb.display = app.display;
  gb.config = app.config;
  gb.context = app.context;
  XrSessionCreateInfo sci{XR_TYPE_SESSION_CREATE_INFO};
  sci.next = &gb;
  sci.systemId = app.system;
  XR_CHECK(xrCreateSession(app.instance, &sci, &app.session));

  XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
  rs.poseInReferenceSpace.orientation.w = 1;
  rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
  XR_CHECK(xrCreateReferenceSpace(app.session, &rs, &app.localSpace));
  rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
  XR_CHECK(xrCreateReferenceSpace(app.session, &rs, &app.viewSpace));
  // the room (guardian boundary): placements are saved relative to it
  rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_STAGE;
  if (XR_FAILED(xrCreateReferenceSpace(app.session, &rs, &app.stageSpace))) app.stageSpace = XR_NULL_HANDLE;

  if (app.hasPassthrough) {
    PFN_xrCreatePassthroughFB createPt = nullptr;
    PFN_xrCreatePassthroughLayerFB createLayer = nullptr;
    xrGetInstanceProcAddr(app.instance, "xrCreatePassthroughFB", reinterpret_cast<PFN_xrVoidFunction*>(&createPt));
    xrGetInstanceProcAddr(app.instance, "xrCreatePassthroughLayerFB",
                          reinterpret_cast<PFN_xrVoidFunction*>(&createLayer));
    XrPassthroughCreateInfoFB pci{XR_TYPE_PASSTHROUGH_CREATE_INFO_FB};
    XrPassthroughLayerCreateInfoFB lci{XR_TYPE_PASSTHROUGH_LAYER_CREATE_INFO_FB};
    if (createPt && createLayer && XR_SUCCEEDED(createPt(app.session, &pci, &app.passthrough))) {
      lci.passthrough = app.passthrough;
      lci.purpose = XR_PASSTHROUGH_LAYER_PURPOSE_RECONSTRUCTION_FB;
      if (XR_FAILED(createLayer(app.session, &lci, &app.passthroughLayer))) app.passthroughLayer = XR_NULL_HANDLE;
    }
    app.hasPassthrough = app.passthroughLayer != XR_NULL_HANDLE;
  }
  LOGI("passthrough %s, room space %s", app.hasPassthrough ? "available" : "unavailable",
       app.stageSpace ? "available" : "unavailable");

  uint32_t nViews = 0;
  XR_CHECK(xrEnumerateViewConfigurationViews(app.instance, app.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0,
                                             &nViews, nullptr));
  app.viewConfigs.assign(nViews, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
  XR_CHECK(xrEnumerateViewConfigurationViews(app.instance, app.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                                             nViews, &nViews, app.viewConfigs.data()));
  if (nViews < 2) return false;

  uint32_t nFormats = 0;
  XR_CHECK(xrEnumerateSwapchainFormats(app.session, 0, &nFormats, nullptr));
  std::vector<int64_t> formats(nFormats);
  XR_CHECK(xrEnumerateSwapchainFormats(app.session, nFormats, &nFormats, formats.data()));
  int64_t format = formats.empty() ? GL_RGBA8 : formats[0];
  for (int64_t f : formats)
    if (f == GL_SRGB8_ALPHA8) format = f;  // the compositor expects sRGB

  if (app.hasFoveation) {
    PFN_xrCreateFoveationProfileFB createProfile = nullptr;
    xrGetInstanceProcAddr(app.instance, "xrCreateFoveationProfileFB",
                          reinterpret_cast<PFN_xrVoidFunction*>(&createProfile));
    XrFoveationLevelProfileCreateInfoFB level{XR_TYPE_FOVEATION_LEVEL_PROFILE_CREATE_INFO_FB};
    level.level = XR_FOVEATION_LEVEL_HIGH_FB;
    level.verticalOffset = 0;
    level.dynamic = XR_FOVEATION_DYNAMIC_LEVEL_ENABLED_FB;  // the runtime backs off when there's headroom
    XrFoveationProfileCreateInfoFB pci{XR_TYPE_FOVEATION_PROFILE_CREATE_INFO_FB};
    pci.next = &level;
    if (!createProfile || XR_FAILED(createProfile(app.session, &pci, &app.foveation))) app.hasFoveation = false;
  }
  PFN_xrUpdateSwapchainFB updateSwapchain = nullptr;
  if (app.hasFoveation)
    xrGetInstanceProcAddr(app.instance, "xrUpdateSwapchainFB", reinterpret_cast<PFN_xrVoidFunction*>(&updateSwapchain));

  for (int e = 0; e < 2; e++) {
    Swapchain& sc = app.eyes[e];
    sc.width = int(app.viewConfigs[e].recommendedImageRectWidth);
    sc.height = int(app.viewConfigs[e].recommendedImageRectHeight);
    XrSwapchainCreateInfo sci2{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    sci2.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    sci2.format = format;
    sci2.sampleCount = 1;
    sci2.width = uint32_t(sc.width);
    sci2.height = uint32_t(sc.height);
    sci2.faceCount = 1;
    sci2.arraySize = 1;
    sci2.mipCount = 1;
    XR_CHECK(xrCreateSwapchain(app.session, &sci2, &sc.handle));
    if (updateSwapchain) {
      XrSwapchainStateFoveationFB fov{XR_TYPE_SWAPCHAIN_STATE_FOVEATION_FB};
      fov.profile = app.foveation;
      if (XR_FAILED(updateSwapchain(sc.handle, reinterpret_cast<XrSwapchainStateBaseHeaderFB*>(&fov))))
        LOGE("foveation not applied to eye %d", e);
    }
    uint32_t nImages = 0;
    XR_CHECK(xrEnumerateSwapchainImages(sc.handle, 0, &nImages, nullptr));
    sc.images.assign(nImages, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
    XR_CHECK(xrEnumerateSwapchainImages(sc.handle, nImages, &nImages,
                                        reinterpret_cast<XrSwapchainImageBaseHeader*>(sc.images.data())));
    sc.fbos.resize(nImages);
    glGenFramebuffers(GLsizei(nImages), sc.fbos.data());
    for (uint32_t i = 0; i < nImages; i++) {
      glBindFramebuffer(GL_FRAMEBUFFER, sc.fbos[i]);
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sc.images[i].image, 0);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    LOGI("eye %d: %dx%d, %u images, format 0x%llx, foveation %d", e, sc.width, sc.height, nImages,
         (long long)format, app.hasFoveation ? 1 : 0);
  }
  app.hudProg = buildHudProgram();
  glGenVertexArrays(1, &app.hudVao);
  return true;
}

bool initActions(App& app) {
  XrActionSetCreateInfo asci{XR_TYPE_ACTION_SET_CREATE_INFO};
  std::strcpy(asci.actionSetName, "viewer");
  std::strcpy(asci.localizedActionSetName, "Viewer");
  XR_CHECK(xrCreateActionSet(app.instance, &asci, &app.actionSet));
  auto make = [&](const char* name, const char* label, XrActionType type, XrAction* out) {
    XrActionCreateInfo aci{XR_TYPE_ACTION_CREATE_INFO};
    std::strcpy(aci.actionName, name);
    std::strcpy(aci.localizedActionName, label);
    aci.actionType = type;
    return xrCreateAction(app.actionSet, &aci, out);
  };
  XR_CHECK(make("move", "Move", XR_ACTION_TYPE_VECTOR2F_INPUT, &app.leftStick));
  XR_CHECK(make("turn", "Turn / scrub / up-down", XR_ACTION_TYPE_VECTOR2F_INPUT, &app.rightStick));
  XR_CHECK(make("reset", "Back to start", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.resetAction));
  XR_CHECK(make("exit", "Leave VR", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.exitAction));
  XR_CHECK(make("primary", "Next / play-pause", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.rightTrigger));
  XR_CHECK(make("secondary", "Previous", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.leftTrigger));
  XR_CHECK(make("sound", "Sound on / off", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.soundAction));
  XR_CHECK(make("quality", "Detail / smooth", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.modeAction));
  XR_CHECK(make("passthrough", "Your room on / off", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.passthroughAction));
  XR_CHECK(make("grab_left", "Grab (left)", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.leftGrip));
  XR_CHECK(make("grab_right", "Grab (right)", XR_ACTION_TYPE_BOOLEAN_INPUT, &app.rightGrip));
  XR_CHECK(make("hand_left", "Left hand", XR_ACTION_TYPE_POSE_INPUT, &app.leftPose));
  XR_CHECK(make("hand_right", "Right hand", XR_ACTION_TYPE_POSE_INPUT, &app.rightPose));

  auto path = [&](const char* s) {
    XrPath p;
    xrStringToPath(app.instance, s, &p);
    return p;
  };
  std::vector<XrActionSuggestedBinding> b = {
      {app.leftStick, path("/user/hand/left/input/thumbstick")},
      {app.rightStick, path("/user/hand/right/input/thumbstick")},
      {app.resetAction, path("/user/hand/right/input/a/click")},
      {app.passthroughAction, path("/user/hand/left/input/x/click")},
      {app.leftGrip, path("/user/hand/left/input/squeeze/value")},
      {app.rightGrip, path("/user/hand/right/input/squeeze/value")},
      {app.leftPose, path("/user/hand/left/input/grip/pose")},
      {app.rightPose, path("/user/hand/right/input/grip/pose")},
      {app.exitAction, path("/user/hand/right/input/b/click")},
      {app.exitAction, path("/user/hand/left/input/y/click")},
      {app.rightTrigger, path("/user/hand/right/input/trigger/value")},
      {app.leftTrigger, path("/user/hand/left/input/trigger/value")},
      {app.soundAction, path("/user/hand/right/input/thumbstick/click")},
      {app.modeAction, path("/user/hand/left/input/thumbstick/click")},
  };
  XrInteractionProfileSuggestedBinding sb{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
  sb.interactionProfile = path("/interaction_profiles/oculus/touch_controller");
  sb.suggestedBindings = b.data();
  sb.countSuggestedBindings = uint32_t(b.size());
  XR_CHECK(xrSuggestInteractionProfileBindings(app.instance, &sb));

  XrSessionActionSetsAttachInfo ai{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
  ai.countActionSets = 1;
  ai.actionSets = &app.actionSet;
  XR_CHECK(xrAttachSessionActionSets(app.session, &ai));
  XrActionSpaceCreateInfo asi{XR_TYPE_ACTION_SPACE_CREATE_INFO};
  asi.poseInActionSpace.orientation.w = 1;
  asi.action = app.leftPose;
  XR_CHECK(xrCreateActionSpace(app.session, &asi, &app.leftHand));
  asi.action = app.rightPose;
  XR_CHECK(xrCreateActionSpace(app.session, &asi, &app.rightHand));
  return true;
}

void setPassthrough(App& app, bool on);

void pollXrEvents(App& app) {
  XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
  while (xrPollEvent(app.instance, &ev) == XR_SUCCESS) {
    if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
      auto* sc = reinterpret_cast<XrEventDataSessionStateChanged*>(&ev);
      app.state = sc->state;
      LOGI("session state %d", int(sc->state));
      if (sc->state == XR_SESSION_STATE_READY) {
        XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
        bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        app.running = XR_SUCCEEDED(xrBeginSession(app.session, &bi));
        if (app.running && gPassthroughPref) setPassthrough(app, true);
      } else if (sc->state == XR_SESSION_STATE_STOPPING) {
        LOGI("ending session");
        xrEndSession(app.session);
        LOGI("session ended");
        app.running = false;
      } else if (sc->state == XR_SESSION_STATE_EXITING || sc->state == XR_SESSION_STATE_LOSS_PENDING) {
        app.quit = true;
      }
    } else if (ev.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
      app.quit = true;
    }
    ev = {XR_TYPE_EVENT_DATA_BUFFER};
  }
}

bool pressed(App& app, XrAction a) {
  XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
  gi.action = a;
  XrActionStateBoolean s{XR_TYPE_ACTION_STATE_BOOLEAN};
  return XR_SUCCEEDED(xrGetActionStateBoolean(app.session, &gi, &s)) && s.isActive && s.changedSinceLastSync &&
         s.currentState;
}

XrVector2f readStick(App& app, XrAction a) {
  XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
  gi.action = a;
  XrActionStateVector2f s{XR_TYPE_ACTION_STATE_VECTOR2F};
  if (XR_SUCCEEDED(xrGetActionStateVector2f(app.session, &gi, &s)) && s.isActive) return s.currentState;
  return {0, 0};
}

// Put the scene's start camera where the head is now, facing where it looks (level).
void placeAtHead(App& app, const XrPosef& head) {
  Mat4 h = fromPose(head);
  // rotationY(yaw) turns -z onto the head's level forward (-h.m[8], -h.m[10])
  float yaw = std::atan2(h.m[8], h.m[10]);
  app.placement = mul(mul(translation(head.position.x, head.position.y, head.position.z), rotationY(yaw)),
                      scenePlacement(app.camera));
  app.placed = true;
}

// ---- mixed reality: passthrough, grab to place, pin in the room

// The scene's lowest solid point along its "up" (1st percentile of reasonably opaque splats,
// so a few strays underneath don't count): what "put it on the floor" rests on the floor.
bool computeLowPoint(const std::vector<uint8_t>& sv16, const float* cam, float* out) {
  if (sv16.size() < 32) return false;
  uint32_t n;
  float bmin[3], bmax[3];
  std::memcpy(&n, sv16.data() + 4, 4);
  std::memcpy(bmin, sv16.data() + 8, 12);
  std::memcpy(bmax, sv16.data() + 20, 12);
  if (!n || sv16.size() < 32 + size_t(n) * 16) return false;
  float up[3] = {cam[6], cam[7], cam[8]};
  float ul = std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
  if (ul < 1e-6f) return false;
  for (float& v : up) v /= ul;
  const uint32_t stride = std::max<uint32_t>(1, n / 200000);
  std::vector<std::pair<float, uint32_t>> h;
  h.reserve(n / stride + 1);
  auto point = [&](uint32_t i, float* p) {
    const uint8_t* s = sv16.data() + 32 + size_t(i) * 16;
    uint16_t q[3];
    std::memcpy(q, s, 6);
    for (int k = 0; k < 3; k++) p[k] = bmin[k] + (bmax[k] - bmin[k]) * q[k] / 65535.f;
  };
  for (uint32_t i = 0; i < n; i += stride) {
    if (sv16[32 + size_t(i) * 16 + 15] < 64) continue;  // faint splats don't hold anything up
    float p[3];
    point(i, p);
    h.emplace_back(p[0] * up[0] + p[1] * up[1] + p[2] * up[2], i);
  }
  if (h.size() < 100) return false;
  auto nth = h.begin() + long(h.size() / 100);
  std::nth_element(h.begin(), nth, h.end());
  point(nth->second, out);
  return true;
}

void setPassthrough(App& app, bool on) {
  if (!app.hasPassthrough) on = false;
  if (on == app.mr) return;
  const char* names[2][2] = {{"xrPassthroughPauseFB", "xrPassthroughLayerPauseFB"},
                             {"xrPassthroughStartFB", "xrPassthroughLayerResumeFB"}};
  PFN_xrPassthroughStartFB ptFn = nullptr;  // start / pause share a signature
  PFN_xrPassthroughLayerResumeFB layerFn = nullptr;
  xrGetInstanceProcAddr(app.instance, names[on][0], reinterpret_cast<PFN_xrVoidFunction*>(&ptFn));
  xrGetInstanceProcAddr(app.instance, names[on][1], reinterpret_cast<PFN_xrVoidFunction*>(&layerFn));
  if (on) {
    if (ptFn) ptFn(app.passthrough);
    if (layerFn) layerFn(app.passthroughLayer);
  } else {
    if (layerFn) layerFn(app.passthroughLayer);
    if (ptFn) ptFn(app.passthrough);
  }
  app.mr = on;
  LOGI("passthrough %s", on ? "on" : "off");
}

bool locate(App& app, XrSpace space, Mat4* out) {
  if (!space) return false;
  XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
  if (XR_FAILED(xrLocateSpace(space, app.localSpace, app.displayTime, &loc))) return false;
  if (!(loc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) ||
      !(loc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT))
    return false;
  *out = fromPose(loc.pose);
  return true;
}

Mat4 uniformScale(float k) {
  Mat4 r = identity();
  r.m[0] = r.m[5] = r.m[10] = k;
  return r;
}

void sendPin(App& app, const float* m) {  // m == nullptr: forget the pin
  if (!gActivityClass || !gOnPlacement) return;
  JNIEnv* env = threadEnv(app);
  if (!env) return;
  jfloatArray arr = nullptr;
  if (m) {
    arr = env->NewFloatArray(16);
    env->SetFloatArrayRegion(arr, 0, 16, m);
  }
  env->CallStaticVoidMethod(gActivityClass, gOnPlacement, arr);
  if (arr) env->DeleteLocalRef(arr);
}

// Remember where the scene is in the room (STAGE space), so it reappears there next time.
void savePin(App& app) {
  Mat4 stage;
  if (!locate(app, app.stageSpace, &stage)) return;
  Mat4 pinned = mul(invertRigid(stage), app.placement);
  std::memcpy(app.pin, pinned.m, sizeof(app.pin));
  app.hasPin = true;
  sendPin(app, pinned.m);
  LOGI("placement pinned in the room");
}

// Scene's saved spot in the room, if any (needs the room space to be tracked).
bool placeFromPin(App& app) {
  Mat4 stage;
  if (!app.hasPin || !locate(app, app.stageSpace, &stage)) return false;
  Mat4 pinned;
  std::memcpy(pinned.m, app.pin, sizeof(pinned.m));
  app.placement = mul(stage, pinned);
  app.placed = true;
  return true;
}

// Lower (or raise) the photo so its lowest solid point rests on the room's floor.
void dropToFloor(App& app) {
  Mat4 stage;
  if (!app.hasLow || !locate(app, app.stageSpace, &stage)) {
    LOGI("can't put it on the floor (no floor or no low point)");
    return;
  }
  float w[4];
  const float p[4] = {app.lowPoint[0], app.lowPoint[1], app.lowPoint[2], 1.f};
  for (int r = 0; r < 4; r++)
    w[r] = app.placement.m[r] * p[0] + app.placement.m[4 + r] * p[1] + app.placement.m[8 + r] * p[2] +
           app.placement.m[12 + r] * p[3];
  app.placement = mul(translation(0, stage.m[13] - w[1], 0), app.placement);
  savePin(app);
  LOGI("put on the floor (moved %.2f m)", stage.m[13] - w[1]);
}

float yawOf(const Mat4& m) { return std::atan2(m.m[8], m.m[10]); }

// Grips: one hand carries the scene (and turns it with the wrist); both hands also scale
// it by how far apart they move, turning it around the point between them.
void handleGrab(App& app, float dt) {
  XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
  XrActionStateBoolean st{XR_TYPE_ACTION_STATE_BOOLEAN};
  auto down = [&](XrAction a) {
    gi.action = a;
    return XR_SUCCEEDED(xrGetActionStateBoolean(app.session, &gi, &st)) && st.isActive && st.currentState;
  };
  Mat4 lh, rh;
  bool l = down(app.leftGrip) && locate(app, app.leftHand, &lh);
  bool r = down(app.rightGrip) && locate(app, app.rightHand, &rh);
  int mode = l && r ? 3 : r ? 2 : l ? 1 : 0;
  auto pos = [](const Mat4& m, float* out) { out[0] = m.m[12], out[1] = m.m[13], out[2] = m.m[14]; };
  float now[3], yawNow = 0, dist = 1;
  if (mode == 3) {
    float a[3], b[3];
    pos(lh, a);
    pos(rh, b);
    for (int k = 0; k < 3; k++) now[k] = 0.5f * (a[k] + b[k]);
    yawNow = std::atan2(b[0] - a[0], b[2] - a[2]);
    dist = std::max(0.02f, std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) +
                                     (b[2] - a[2]) * (b[2] - a[2])));
  } else if (mode) {
    const Mat4& h = mode == 1 ? lh : rh;
    pos(h, now);
    yawNow = yawOf(h);
  }
  if (mode != app.grabMode) {  // grab started, ended or changed hands: new reference
    bool released = app.grabMode && !mode;
    app.grabMode = mode;
    app.grabStart = app.placement;
    std::memcpy(app.grabPos0, now, sizeof(now));
    app.grabYaw0 = yawNow;
    app.grabDist0 = dist;
    app.grabLift = 0;
    if (released) savePin(app);
    return;
  }
  if (!mode) return;
  // either stick up / down raises or lowers what you're holding (floor, ceiling, table)
  XrVector2f ls = readStick(app, app.leftStick), rs = readStick(app, app.rightStick);
  float y = std::fabs(ls.y) > std::fabs(rs.y) ? ls.y : rs.y;
  if (std::fabs(y) > 0.15f) app.grabLift += y * 1.0f * dt;
  float k = mode == 3 ? std::clamp(dist / app.grabDist0, 0.05f, 20.f) : 1.f;
  app.placement = mul(mul(mul(mul(translation(now[0], now[1] + app.grabLift, now[2]), rotationY(yawNow - app.grabYaw0)),
                              uniformScale(k)),
                          translation(-app.grabPos0[0], -app.grabPos0[1], -app.grabPos0[2])),
                      app.grabStart);
}

// ---- video

double nowSeconds(XrTime t) { return double(t) * 1e-9; }

double videoTime(const App& app, double now) {
  double t = app.startFrame / app.fps + (app.playing ? now - app.playStart : 0.0);
  double len = app.frameCount / app.fps;
  return len > 0 ? std::fmod(std::fmod(t, len) + len, len) : 0;  // loops
}

void setVideoTime(App& app, double t, double now) {
  app.startFrame = t * app.fps;
  app.playStart = now;
  app.audioDirty = true;
}

void showHud(App& app, double now, double seconds = 2.5) {
  if (now > app.hudUntil) app.hudPlaced = false;  // was hidden: put it in front again
  app.hudUntil = std::max(app.hudUntil, now + seconds);
}

void syncAudio(App& app, double now) {
  if (!app.video || !app.hasAudio || !gActivityClass) return;
  if (!app.audioDirty && now - app.lastAudioSync < 0.5) return;
  JNIEnv* env = threadEnv(app);
  if (!env) return;
  env->CallStaticVoidMethod(gActivityClass, gOnAudio, jboolean(app.playing), jfloat(videoTime(app, now)),
                            jboolean(app.muted));
  app.lastAudioSync = now;
  app.audioDirty = false;
}

// upload the frame for the current time (static part stays on the GPU)
void updateVideoFrame(App& app, double now) {
  int f = int(std::floor(videoTime(app, now) * app.fps));
  f = std::clamp(f, 0, app.frameCount - 1);
  if (f == app.shownFrame) return;
  std::lock_guard<std::mutex> lock(gMutex);
  if (!gScene.video || f >= int(gScene.frames.size())) return;
  const FrameRef& fr = gScene.frames[size_t(f)];
  if (!fr.data || fr.size < 32) return;
  uint32_t n;
  std::memcpy(&n, fr.data + 4, 4);
  if (fr.size < 32 + size_t(n) * 16) return;
  app.renderer.upload(fr.data + 32, app.staticCount, n);
  if (app.staticCount) {
    app.renderer.setFrame(app.staticCount + n, app.staticMin, app.staticMax, app.lsMin, app.lsRange);
  } else {
    float bmin[3], bmax[3];
    std::memcpy(bmin, fr.data + 8, 12);
    std::memcpy(bmax, fr.data + 20, 12);
    app.renderer.setFrame(n, bmin, bmax, app.lsMin, app.lsRange);
  }
  app.shownFrame = f;
}

// take over a scene the Java side handed in
void applyScene(App& app, double now) {
  std::lock_guard<std::mutex> lock(gMutex);
  if (gGeneration == app.generation) return;
  app.generation = gGeneration;
  std::memcpy(app.camera, gScene.camera, sizeof(app.camera));
  app.hasPin = gScene.hasPin;
  if (app.hasPin) std::memcpy(app.pin, gScene.pin, sizeof(app.pin));
  app.video = gScene.video;
  app.loaded = false;
  app.shownFrame = -1;
  if (!gScene.video) {
    app.loaded = !gScene.photo.empty() && app.renderer.load(gScene.photo.data(), gScene.photo.size());
    app.hasLow = app.loaded && computeLowPoint(gScene.photo, gScene.camera, app.lowPoint);
    std::vector<uint8_t>().swap(gScene.photo);  // the GPU has it now
    LOGI("photo: %u splats", app.renderer.splatCount());
  } else {
    app.frameCount = int(gScene.frames.size());
    app.fps = gScene.fps;
    app.lsMin = gScene.lsMin;
    app.lsRange = gScene.lsRange;
    app.hasAudio = gScene.hasAudio;
    app.staticCount = 0;
    uint32_t maxFrame = 0;
    for (auto& fr : gScene.frames)
      if (fr.data && fr.size >= 32) {
        uint32_t n;
        std::memcpy(&n, fr.data + 4, 4);
        maxFrame = std::max(maxFrame, n);
      }
    const FrameRef& st = gScene.staticPart;
    if (st.data && st.size >= 32) {
      std::memcpy(&app.staticCount, st.data + 4, 4);
      std::memcpy(app.staticMin, st.data + 8, 12);
      std::memcpy(app.staticMax, st.data + 20, 12);
    }
    app.loaded = app.frameCount > 0 && app.renderer.reserve(app.staticCount + maxFrame);
    if (app.loaded && app.staticCount) app.renderer.upload(st.data + 32, 0, app.staticCount);
    app.playing = true;
    app.muted = true;
    setVideoTime(app, 0, now);
    showHud(app, now, 4);
    LOGI("video: %d frames at %.1f fps, static %u, up to %u moving", app.frameCount, app.fps, app.staticCount,
         maxFrame);
  }
  if (!app.loaded) LOGE("scene: %s", app.renderer.error().c_str());
  if (gScene.video) app.hasLow = false;
  app.placed = false;  // new scene: start in front of the viewer again
}

void applyStep(App& app);

void handleInput(App& app, const XrPosef& head, float dt, double now) {
  XrActiveActionSet active{app.actionSet, XR_NULL_PATH};
  XrActionsSyncInfo si{XR_TYPE_ACTIONS_SYNC_INFO};
  si.countActiveActionSets = 1;
  si.activeActionSets = &active;
  if (XR_FAILED(xrSyncActions(app.session, &si))) return;

  if (pressed(app, app.exitAction)) {
    xrRequestExitSession(app.session);
    return;
  }
  if (pressed(app, app.resetAction)) {  // back in front of you; forget the saved spot
    placeAtHead(app, head);
    if (app.hasPin) {
      app.hasPin = false;
      sendPin(app, nullptr);
    }
  }
  if (pressed(app, app.passthroughAction) && app.hasPassthrough) {
    setPassthrough(app, !app.mr);
    if (gActivityClass && gOnPassthrough)
      if (JNIEnv* env = threadEnv(app)) env->CallStaticVoidMethod(gActivityClass, gOnPassthrough, jboolean(app.mr));
  }
  handleGrab(app, dt);
  if (pressed(app, app.modeAction)) {
    app.detailMode = !app.detailMode;
    app.step = 0;
    applyStep(app);
    app.badWindows = app.calmWindows = 0;
    app.upWait = 15.0;
    LOGI("quality mode: %s", app.detailMode ? "detail (~36 fps)" : "smooth (72 fps)");
  }
  if (app.grabMode) return;  // holding the splat: the sticks raise / lower it instead

  XrVector2f l = readStick(app, app.leftStick);
  XrVector2f r = readStick(app, app.rightStick);
  auto dead = [](float v) { return std::fabs(v) < 0.15f ? 0.f : v; };

  if (app.video) {
    if (pressed(app, app.rightTrigger)) {
      double t = videoTime(app, now);
      app.playing = !app.playing;
      setVideoTime(app, t, now);
      showHud(app, now);
    }
    if (pressed(app, app.soundAction) && app.hasAudio) {
      app.muted = !app.muted;
      app.audioDirty = true;
      showHud(app, now);
    }
    if (std::fabs(r.x) > 0.2f) {  // scrub: up to 3x speed either way
      double t = videoTime(app, now) + double(r.x) * 3.0 * dt;
      setVideoTime(app, t, now);
      showHud(app, now);
    }
  } else {
    if (pressed(app, app.rightTrigger) && gActivityClass) {
      if (JNIEnv* env = threadEnv(app)) env->CallStaticVoidMethod(gActivityClass, gOnStep, jint(1));
    }
    if (pressed(app, app.leftTrigger) && gActivityClass) {
      if (JNIEnv* env = threadEnv(app)) env->CallStaticVoidMethod(gActivityClass, gOnStep, jint(-1));
    }
    if (pressed(app, app.soundAction)) dropToFloor(app);  // right stick click: on the floor
    if (app.turnArmed && std::fabs(r.x) > 0.7f) {
      float a = r.x > 0 ? -0.5236f : 0.5236f;  // 30°, stick right turns right
      const float px = head.position.x, pz = head.position.z;
      app.placement = mul(mul(mul(translation(px, 0, pz), rotationY(-a)), translation(-px, 0, -pz)), app.placement);
      app.turnArmed = false;
      app.moveDirty = true;
      app.movedAt = now;
    } else if (std::fabs(r.x) < 0.3f) {
      app.turnArmed = true;
    }
  }

  Mat4 h = fromPose(head);
  float fx = -h.m[8], fz = -h.m[10];  // level forward
  float fl = std::sqrt(fx * fx + fz * fz);
  if (fl > 1e-4f) {
    fx /= fl;
    fz /= fl;
  }
  float rx = -fz, rz = fx;  // level right
  const float speed = 1.2f;  // m/s
  float mx = (dead(l.x) * rx + dead(l.y) * fx) * speed * dt;
  float mz = (dead(l.x) * rz + dead(l.y) * fz) * speed * dt;
  float my = dead(r.y) * 0.8f * dt;
  if (mx != 0 || my != 0 || mz != 0) {
    app.placement = mul(translation(-mx, -my, -mz), app.placement);
    app.moveDirty = true;
    app.movedAt = now;
  }
  // in your room (or once pinned), stick moves count as placing it too
  if (app.moveDirty && now - app.movedAt > 0.5) {
    app.moveDirty = false;
    if (app.mr || app.hasPin) savePin(app);
  }
}

View eyeView(const App& app, const XrView& v, int w, int h) {
  Mat4 viewGl = invertRigid(fromPose(v.pose));
  Mat4 projGl = projection(v.fov, 0.05f, 1000.f);
  Mat4 view = mul(kFlipYZ, mul(viewGl, app.placement));
  Mat4 proj = mul(projGl, kFlipYZ);
  View out{};
  std::memcpy(out.view, view.m, sizeof(out.view));
  std::memcpy(out.proj, proj.m, sizeof(out.proj));
  out.fx = projGl.m[0] * w / 2;
  out.fy = projGl.m[5] * h / 2;
  out.width = w;
  out.height = h;
  return out;
}

// Progress bar about 1 m ahead and a bit below eye level, facing the viewer.
void placeHud(App& app, const XrPosef& head) {
  Mat4 h = fromPose(head);
  float fx = -h.m[8], fz = -h.m[10];
  float fl = std::sqrt(fx * fx + fz * fz);
  if (fl < 1e-4f) fx = 0, fz = -1, fl = 1;
  fx /= fl;
  fz /= fl;
  float yaw = std::atan2(-fx, -fz);  // rotationY(yaw) * (0,0,-1) = forward
  app.hudModel = mul(translation(head.position.x + fx * 1.0f, head.position.y - 0.35f, head.position.z + fz * 1.0f),
                     rotationY(yaw));
  // tilt the face up towards the eyes: its normal (+z) leans to +y
  Mat4 tilt = identity();
  float a = 0.33f;
  tilt.m[5] = std::cos(a);
  tilt.m[6] = -std::sin(a);
  tilt.m[9] = std::sin(a);
  tilt.m[10] = std::cos(a);
  app.hudModel = mul(app.hudModel, tilt);
  app.hudPlaced = true;
}

void drawHud(App& app, const XrView& v, double now) {
  if (!app.video || now > app.hudUntil || !app.hudProg) return;
  Mat4 vp = mul(projection(v.fov, 0.05f, 100.f), invertRigid(fromPose(v.pose)));
  glDisable(GL_BLEND);
  glUseProgram(app.hudProg);
  glBindVertexArray(app.hudVao);
  GLint uMvp = glGetUniformLocation(app.hudProg, "u_mvp"), uColor = glGetUniformLocation(app.hudProg, "u_color");
  auto quad = [&](float cx, float cy, float w, float h, float r, float g, float b) {
    Mat4 m = identity();
    m.m[0] = w;
    m.m[5] = h;
    m.m[12] = cx;
    m.m[13] = cy;
    m.m[14] = 0.001f;
    Mat4 mvp = mul(vp, mul(app.hudModel, m));
    glUniformMatrix4fv(uMvp, 1, GL_FALSE, mvp.m);
    glUniform4f(uColor, r, g, b, 1);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
  };
  const float W = 0.6f;  // bar length (m)
  double len = app.frameCount / app.fps;
  float f = len > 0 ? float(videoTime(app, now) / len) : 0;
  quad(0, 0, W + 0.12f, 0.07f, 0.055f, 0.063f, 0.086f);                                  // panel
  quad(-W / 2 + W * f / 2, 0, W * f, 0.012f, 0.22f, 0.74f, 0.97f);                        // played
  quad(W * f / 2, 0, W * (1 - f), 0.012f, 0.25f, 0.27f, 0.32f);                          // left
  quad(-W / 2 + W * f, 0, 0.012f, 0.04f, 1, 1, 1);                                       // playhead
  if (app.playing) quad(-W / 2 - 0.03f, 0, 0.018f, 0.018f, 0.3f, 0.85f, 0.45f);          // playing: green
  else quad(-W / 2 - 0.03f, 0, 0.018f, 0.018f, 1.0f, 0.83f, 0.47f);                       // paused: amber
  if (app.hasAudio)
    quad(W / 2 + 0.03f, 0, 0.018f, 0.018f, app.muted ? 0.4f : 0.22f, app.muted ? 0.42f : 0.74f, app.muted ? 0.48f : 0.97f);
  glBindVertexArray(0);
}

// Shrink the eye buffers while frames are missed, grow them back when there's headroom.
// Quality ladders, best first: {detail cut (px), eye buffer scale}. The governor steps
// down while frames are late and back up after a few calm seconds.
struct Step {
  float cut, scale;
};
// Detail (default): full splats and resolution, ~36 fps (every other display refresh;
// the headset keeps head turns smooth in between)
const Step kDetail[] = {{0.0f, 1.0f}, {0.0f, 0.9f}, {0.25f, 0.9f}, {0.25f, 0.8f}, {0.5f, 0.8f},
                        {0.5f, 0.72f}, {0.75f, 0.72f}, {1.0f, 0.65f}, {1.5f, 0.6f}};
// Smooth: full display rate, fine detail goes first
const Step kSmooth[] = {{0.5f, 0.9f}, {0.75f, 0.85f}, {1.0f, 0.8f}, {1.25f, 0.75f}, {1.5f, 0.7f},
                        {1.5f, 0.65f}, {2.0f, 0.6f}, {2.5f, 0.55f}, {3.0f, 0.5f}};

void applyStep(App& app) {
  const Step* ladder = app.detailMode ? kDetail : kSmooth;
  int n = int((app.detailMode ? sizeof(kDetail) : sizeof(kSmooth)) / sizeof(Step));
  app.step = std::clamp(app.step, 0, n - 1);
  app.renderer.setMinPixels(ladder[app.step].cut);
  app.scale = ladder[app.step].scale;
}

// Holds the quality step steady: one-off slow frames (a dense spot, a fast head turn) are
// ignored. It steps down only after ~4 s of mostly late frames, and back up only after a
// long calm stretch; if a step up soon has to be undone, it waits longer before trying again.
void adaptResolution(App& app, const XrFrameState& fs) {
  const double now = nowSeconds(fs.predictedDisplayTime);
  const XrDuration target = fs.predictedDisplayPeriod * (app.detailMode ? 2 : 1);
  if (app.lastDisplayTime) {
    XrDuration step = fs.predictedDisplayTime - app.lastDisplayTime;
    if (step > target + fs.predictedDisplayPeriod / 2) app.missedInWindow++;
  }
  app.lastDisplayTime = fs.predictedDisplayTime;
  app.frameWindow++;
  if (app.windowStart == 0) app.windowStart = now;
  if (now - app.windowStart < 1.0) return;  // judge one-second windows

  const int n = int((app.detailMode ? sizeof(kDetail) : sizeof(kSmooth)) / sizeof(Step));
  const bool bad = app.missedInWindow * 4 > app.frameWindow;  // over a quarter of frames late
  const bool calm = app.missedInWindow == 0;
  app.badWindows = bad ? app.badWindows + 1 : 0;
  app.calmWindows = calm ? app.calmWindows + 1 : 0;
  if (app.badWindows >= 4 && app.step < n - 1) {
    if (now - app.lastStepUp < 30.0) app.upWait = std::min(app.upWait * 2.0, 240.0);  // it didn't hold
    app.step++;
    applyStep(app);
    app.badWindows = 0;
    app.calmWindows = 0;
    LOGI("slow for 4 s: step %d (detail cut %.2f px, eye buffer scale %.2f); next step up after %.0f s calm",
         app.step, app.renderer.minPixels(), app.scale, app.upWait);
  } else if (app.calmWindows >= app.upWait && app.step > 0) {
    app.step--;
    applyStep(app);
    app.calmWindows = 0;
    app.lastStepUp = now;
    LOGI("steady: back up to step %d", app.step);
  }
  app.windowStart = now;
  app.frameWindow = 0;
  app.missedInWindow = 0;
}

void renderFrame(App& app) {
  XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
  XrFrameState fs{XR_TYPE_FRAME_STATE};
  const bool trace = app.frameNo < 3;  // log every stage of the first frames
  if (trace) LOGI("frame %ld: wait", app.frameNo);
  const double w0 = monoSeconds();
  if (XR_FAILED(xrWaitFrame(app.session, &wi, &fs))) return;
  const double w1 = monoSeconds();
  app.waitSum += w1 - w0;
  if (++app.statFrames >= 144 || app.statStart == 0) {
    if (app.statStart > 0) {
      auto avg = [&](int k) { return app.gpuSamples[k] ? app.gpuSum[k] / app.gpuSamples[k] : -1.0; };
      LOGI("%.1f fps (%.1f ms/frame waiting), eye scale %.2f, detail cut %.2f px, drawing %u of %u splats; "
           "GPU ms: sort+prepare %.1f, left eye %.1f, right eye %.1f",
           app.statFrames / (w1 - app.statStart), 1000 * app.waitSum / app.statFrames, app.scale,
           app.renderer.minPixels(), app.renderer.lastDrawnCount(), app.renderer.splatCount(), avg(0), avg(1),
           avg(2));
      for (int k = 0; k < 3; k++) app.gpuSum[k] = 0, app.gpuSamples[k] = 0;
    }
    app.statStart = w1;
    app.statFrames = 0;
    app.waitSum = 0;
  }
  XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
  if (XR_FAILED(xrBeginFrame(app.session, &bi))) return;
  const double now = nowSeconds(fs.predictedDisplayTime);
  adaptResolution(app, fs);
  applyScene(app, now);

  XrCompositionLayerProjectionView projViews[2] = {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                    {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
  XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
  XrCompositionLayerPassthroughFB ptLayer{XR_TYPE_COMPOSITION_LAYER_PASSTHROUGH_FB};
  ptLayer.layerHandle = app.passthroughLayer;
  const XrCompositionLayerBaseHeader* layers[2] = {};
  uint32_t layerCount = 0;
  if (app.mr) layers[layerCount++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&ptLayer);

  XrSpaceLocation headLoc{XR_TYPE_SPACE_LOCATION};
  xrLocateSpace(app.viewSpace, app.localSpace, fs.predictedDisplayTime, &headLoc);
  bool headValid = (headLoc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                   (headLoc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);

  if (fs.shouldRender && app.loaded && headValid) {
    app.displayTime = fs.predictedDisplayTime;
    if (!app.placed && !placeFromPin(app)) placeAtHead(app, headLoc.pose);
    if (app.state == XR_SESSION_STATE_FOCUSED)
      handleInput(app, headLoc.pose, float(fs.predictedDisplayPeriod) * 1e-9f, now);
    if (app.video) {
      if (!app.playing) showHud(app, now, 0.2);  // paused: keep the bar up
      if (now <= app.hudUntil && !app.hudPlaced) placeHud(app, headLoc.pose);
      updateVideoFrame(app, now);
      syncAudio(app, now);
    }

    XrViewLocateInfo vli{XR_TYPE_VIEW_LOCATE_INFO};
    vli.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    vli.displayTime = fs.predictedDisplayTime;
    vli.space = app.localSpace;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView views[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t nViews = 0;
    if (app.loaded && XR_SUCCEEDED(xrLocateViews(app.session, &vli, &vs, 2, &nViews, views)) && nViews == 2 &&
        (vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT)) {
      // sort once for both eyes: from between the eyes, with a frustum wide enough for both
      XrView center = views[0];
      center.pose.position.x = 0.5f * (views[0].pose.position.x + views[1].pose.position.x);
      center.pose.position.y = 0.5f * (views[0].pose.position.y + views[1].pose.position.y);
      center.pose.position.z = 0.5f * (views[0].pose.position.z + views[1].pose.position.z);
      center.fov.angleRight = views[1].fov.angleRight;

      int w[2], h[2];
      for (int e = 0; e < 2; e++) {
        w[e] = std::max(64, int(app.eyes[e].width * app.scale));
        h[e] = std::max(64, int(app.eyes[e].height * app.scale));
      }
      if (trace) LOGI("frame %ld: sort (%dx%d per eye)", app.frameNo, w[0], h[0]);
      gpuBegin(app, 0);
      app.renderer.sort(eyeView(app, center, w[0], h[0]), 1.3f);
      // each visible splat's footprint once per eye (not once per quad corner)
      const View eyes[2] = {eyeView(app, views[0], w[0], h[0]), eyeView(app, views[1], w[1], h[1])};
      app.renderer.prepare(eyes, 2);
      gpuEnd(app);
      if (trace) LOGI("frame %ld: draw", app.frameNo);

      for (int e = 0; e < 2; e++) {
        Swapchain& sc = app.eyes[e];
        uint32_t idx = 0;
        XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
        xrAcquireSwapchainImage(sc.handle, &ai, &idx);
        XrSwapchainImageWaitInfo swi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
        swi.timeout = XR_INFINITE_DURATION;
        xrWaitSwapchainImage(sc.handle, &swi);

        glBindFramebuffer(GL_FRAMEBUFFER, sc.fbos[idx]);
        // colours are already sRGB-encoded (as in the web player): write them as they are
        if (app.srgbWriteControl) glDisable(GL_FRAMEBUFFER_SRGB_EXT);
        glViewport(0, 0, w[e], h[e]);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, w[e], h[e]);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        const View& v = eyes[e];
        gpuBegin(app, 1 + e);
        app.renderer.drawPrepared(v, e);
        // VR: dark backdrop. Passthrough: leave the uncovered pixels transparent (your room)
        if (!app.mr) app.renderer.drawBackground(v, 9.f / 255, 11.f / 255, 16.f / 255);
        gpuEnd(app);
        drawHud(app, views[e], now);
        glDisable(GL_SCISSOR_TEST);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        xrReleaseSwapchainImage(sc.handle, &ri);

        projViews[e].pose = views[e].pose;
        projViews[e].fov = views[e].fov;
        projViews[e].subImage.swapchain = sc.handle;
        projViews[e].subImage.imageRect.offset = {0, 0};
        projViews[e].subImage.imageRect.extent = {w[e], h[e]};
      }
      layer.space = app.localSpace;
      layer.viewCount = 2;
      layer.views = projViews;
      // premultiplied colour + coverage alpha over the passthrough layer
      if (app.mr) layer.layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
      layers[layerCount++] = reinterpret_cast<XrCompositionLayerBaseHeader*>(&layer);
    }
  }

  XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
  ei.displayTime = fs.predictedDisplayTime;
  ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
  ei.layerCount = layerCount;
  ei.layers = layers;
  if (trace) LOGI("frame %ld: submit (%u layers)", app.frameNo, layerCount);
  xrEndFrame(app.session, &ei);
  if (trace) LOGI("frame %ld: done", app.frameNo);
  app.frameNo++;
}

void shutdown(App& app) {
  if (app.video && app.hasAudio && gActivityClass) {  // stop the sound
    if (JNIEnv* env = threadEnv(app)) env->CallStaticVoidMethod(gActivityClass, gOnAudio, JNI_FALSE, 0.f, JNI_TRUE);
  }
  for (auto& sc : app.eyes) {
    if (!sc.fbos.empty()) glDeleteFramebuffers(GLsizei(sc.fbos.size()), sc.fbos.data());
    if (sc.handle) xrDestroySwapchain(sc.handle);
  }
  if (app.hudProg) glDeleteProgram(app.hudProg);
  if (app.hudVao) glDeleteVertexArrays(1, &app.hudVao);
  if (app.foveation) {
    PFN_xrDestroyFoveationProfileFB destroy = nullptr;
    xrGetInstanceProcAddr(app.instance, "xrDestroyFoveationProfileFB", reinterpret_cast<PFN_xrVoidFunction*>(&destroy));
    if (destroy) destroy(app.foveation);
  }
  if (app.passthroughLayer) {
    PFN_xrDestroyPassthroughLayerFB d = nullptr;
    xrGetInstanceProcAddr(app.instance, "xrDestroyPassthroughLayerFB", reinterpret_cast<PFN_xrVoidFunction*>(&d));
    if (d) d(app.passthroughLayer);
  }
  if (app.passthrough) {
    PFN_xrDestroyPassthroughFB d = nullptr;
    xrGetInstanceProcAddr(app.instance, "xrDestroyPassthroughFB", reinterpret_cast<PFN_xrVoidFunction*>(&d));
    if (d) d(app.passthrough);
  }
  if (app.leftHand) xrDestroySpace(app.leftHand);
  if (app.rightHand) xrDestroySpace(app.rightHand);
  if (app.stageSpace) xrDestroySpace(app.stageSpace);
  if (app.actionSet) xrDestroyActionSet(app.actionSet);
  if (app.viewSpace) xrDestroySpace(app.viewSpace);
  if (app.localSpace) xrDestroySpace(app.localSpace);
  if (app.session) xrDestroySession(app.session);
  if (app.instance) xrDestroyInstance(app.instance);
  if (app.display != EGL_NO_DISPLAY) {
    eglMakeCurrent(app.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (app.surface != EGL_NO_SURFACE) eglDestroySurface(app.display, app.surface);
    if (app.context != EGL_NO_CONTEXT) eglDestroyContext(app.display, app.context);
    eglTerminate(app.display);
  }
}

}  // namespace

void android_main(android_app* androidApp) {
  JNIEnv* env = nullptr;
  androidApp->activity->vm->AttachCurrentThread(&env, nullptr);
  App* app = new App();  // big; keep it off the thread stack
  app->android = androidApp;
  androidApp->userData = app;
  androidApp->onAppCmd = onAppCmd;

  if (androidApp->activity->internalDataPath) {
    std::string path = std::string(androidApp->activity->internalDataPath) + "/xr-log.txt";
    gLogFile = std::fopen(path.c_str(), "w");
  }
  LOGI("native VR thread started");
  bool ok = initXr(*app);
  LOGI("OpenXR setup %s", ok ? "ok" : "FAILED");
  ok = ok && initActions(*app);
  // Standard blending in VR: framebuffer fetch + foveated eye buffers is the prime suspect
  // for a GPU hang on Quest 3 (frozen VR view -> "not responding")
  if (ok && !app->renderer.init(false)) {
    LOGE("renderer: %s", app->renderer.error().c_str());
    ok = false;
  }
  if (ok) {
    app->renderer.setMaxRadius(400.f);  // px: huge near splats are what makes VR frames slow
    applyStep(*app);  // detail mode, best step; adapted to the frame rate from here
    const char* ext = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
    app->gpuTimers = ext && std::strstr(ext, "GL_EXT_disjoint_timer_query");
    if (app->gpuTimers) glGenQueries(12, &app->queries[0][0]);
    LOGI("GPU timers %d", app->gpuTimers ? 1 : 0);
    LOGI("renderer ready (framebuffer-fetch blending %d)", app->renderer.usesFetchBlend() ? 1 : 0);
  }
  if (!ok) app->quit = true;

  while (!androidApp->destroyRequested) {
    // events: block while the session isn't running, otherwise just drain
    for (;;) {
      int events = 0;
      android_poll_source* source = nullptr;
      int timeout = (app->running || app->quit) ? 0 : 100;
      if (ALooper_pollOnce(timeout, nullptr, &events, reinterpret_cast<void**>(&source)) < 0) break;
      if (source) source->process(androidApp, source);
      if (androidApp->destroyRequested) break;
    }
    if (androidApp->destroyRequested) break;
    if (app->quit) {
      ANativeActivity_finish(androidApp->activity);
      app->quit = false;
      app->running = false;
      continue;  // wait for destroyRequested
    }
    pollXrEvents(*app);
    if (app->running) renderFrame(*app);
  }

  shutdown(*app);
  delete app;
  LOGI("native VR thread finished");
  if (gLogFile) std::fclose(gLogFile);
  gLogFile = nullptr;
  androidApp->activity->vm->DetachCurrentThread();
}
