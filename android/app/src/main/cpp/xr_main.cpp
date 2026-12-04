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
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "splat_renderer.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "splatter-xr", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "splatter-xr", __VA_ARGS__)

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
};

std::mutex gMutex;
SceneData gScene;
int gGeneration = 0;
JavaVM* gVm = nullptr;
jclass gActivityClass = nullptr;
jmethodID gOnStep = nullptr, gOnAudio = nullptr;

void rememberJava(JNIEnv* env) {
  if (gActivityClass) return;
  env->GetJavaVM(&gVm);
  jclass c = env->FindClass("com/splatter/app/SplatXrActivity");
  gActivityClass = static_cast<jclass>(env->NewGlobalRef(c));
  gOnStep = env->GetStaticMethodID(gActivityClass, "onNativeStep", "(I)V");
  gOnAudio = env->GetStaticMethodID(gActivityClass, "onNativeAudio", "(ZFZ)V");
}

void releaseRefs(JNIEnv* env, SceneData& s) {
  for (jobject r : s.refs) env->DeleteGlobalRef(r);
  s.refs.clear();
}

}  // namespace

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeSetPhoto(JNIEnv* env, jclass,
                                                                                       jobject buf, jint size,
                                                                                       jfloatArray camera) {
  rememberJava(env);
  std::lock_guard<std::mutex> lock(gMutex);
  releaseRefs(env, gScene);
  gScene = SceneData();
  auto* p = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buf));
  gScene.photo.assign(p, p + size);
  if (camera && env->GetArrayLength(camera) == 9) env->GetFloatArrayRegion(camera, 0, 9, gScene.camera);
  gGeneration++;
}

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeClear(JNIEnv* env, jclass) {
  std::lock_guard<std::mutex> lock(gMutex);
  releaseRefs(env, gScene);
  gScene = SceneData();
}

extern "C" JNIEXPORT void JNICALL Java_com_splatter_app_SplatXrActivity_nativeSetVideo(
    JNIEnv* env, jclass, jobjectArray frames, jobject staticBuf, jfloat fps, jfloat lsMin, jfloat lsRange,
    jfloatArray camera, jboolean hasAudio) {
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
  float scale = 0.85f;
  XrTime lastDisplayTime = 0;
  int frameWindow = 0, missedInWindow = 0, calmFrames = 0;
};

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

  auto path = [&](const char* s) {
    XrPath p;
    xrStringToPath(app.instance, s, &p);
    return p;
  };
  std::vector<XrActionSuggestedBinding> b = {
      {app.leftStick, path("/user/hand/left/input/thumbstick")},
      {app.rightStick, path("/user/hand/right/input/thumbstick")},
      {app.resetAction, path("/user/hand/right/input/a/click")},
      {app.resetAction, path("/user/hand/left/input/x/click")},
      {app.exitAction, path("/user/hand/right/input/b/click")},
      {app.exitAction, path("/user/hand/left/input/y/click")},
      {app.rightTrigger, path("/user/hand/right/input/trigger/value")},
      {app.leftTrigger, path("/user/hand/left/input/trigger/value")},
      {app.soundAction, path("/user/hand/right/input/thumbstick/click")},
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
  return true;
}

void pollXrEvents(App& app) {
  XrEventDataBuffer ev{XR_TYPE_EVENT_DATA_BUFFER};
  while (xrPollEvent(app.instance, &ev) == XR_SUCCESS) {
    if (ev.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
      auto* sc = reinterpret_cast<XrEventDataSessionStateChanged*>(&ev);
      app.state = sc->state;
      if (sc->state == XR_SESSION_STATE_READY) {
        XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
        bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
        app.running = XR_SUCCEEDED(xrBeginSession(app.session, &bi));
      } else if (sc->state == XR_SESSION_STATE_STOPPING) {
        xrEndSession(app.session);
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
  app.video = gScene.video;
  app.loaded = false;
  app.shownFrame = -1;
  if (!gScene.video) {
    app.loaded = !gScene.photo.empty() && app.renderer.load(gScene.photo.data(), gScene.photo.size());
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
  app.placed = false;  // new scene: start in front of the viewer again
}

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
  if (pressed(app, app.resetAction)) placeAtHead(app, head);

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
    if (app.turnArmed && std::fabs(r.x) > 0.7f) {
      float a = r.x > 0 ? -0.5236f : 0.5236f;  // 30°, stick right turns right
      const float px = head.position.x, pz = head.position.z;
      app.placement = mul(mul(mul(translation(px, 0, pz), rotationY(-a)), translation(-px, 0, -pz)), app.placement);
      app.turnArmed = false;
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
  if (mx != 0 || my != 0 || mz != 0) app.placement = mul(translation(-mx, -my, -mz), app.placement);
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
void adaptResolution(App& app, const XrFrameState& fs) {
  if (app.lastDisplayTime) {
    XrDuration step = fs.predictedDisplayTime - app.lastDisplayTime;
    if (step > fs.predictedDisplayPeriod * 3 / 2) app.missedInWindow++;
  }
  app.lastDisplayTime = fs.predictedDisplayTime;
  if (++app.frameWindow < 36) return;
  if (app.missedInWindow >= 3) {
    app.scale = std::max(0.5f, app.scale * 0.88f);
    app.calmFrames = 0;
    LOGI("frames late (%d of %d): eye buffer scale %.2f", app.missedInWindow, app.frameWindow, app.scale);
  } else if (app.missedInWindow == 0) {
    app.calmFrames += app.frameWindow;
    if (app.calmFrames > 216 && app.scale < 1.0f) {  // ~3 s smooth at 72 Hz
      app.scale = std::min(1.0f, app.scale * 1.05f);
      app.calmFrames = 0;
    }
  } else {
    app.calmFrames = 0;
  }
  app.frameWindow = 0;
  app.missedInWindow = 0;
}

void renderFrame(App& app) {
  XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
  XrFrameState fs{XR_TYPE_FRAME_STATE};
  if (XR_FAILED(xrWaitFrame(app.session, &wi, &fs))) return;
  XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
  if (XR_FAILED(xrBeginFrame(app.session, &bi))) return;
  const double now = nowSeconds(fs.predictedDisplayTime);
  adaptResolution(app, fs);
  applyScene(app, now);

  XrCompositionLayerProjectionView projViews[2] = {{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                    {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
  XrCompositionLayerProjection layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
  const XrCompositionLayerBaseHeader* layers[1] = {reinterpret_cast<XrCompositionLayerBaseHeader*>(&layer)};
  uint32_t layerCount = 0;

  XrSpaceLocation headLoc{XR_TYPE_SPACE_LOCATION};
  xrLocateSpace(app.viewSpace, app.localSpace, fs.predictedDisplayTime, &headLoc);
  bool headValid = (headLoc.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                   (headLoc.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);

  if (fs.shouldRender && app.loaded && headValid) {
    if (!app.placed) placeAtHead(app, headLoc.pose);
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
      app.renderer.sort(eyeView(app, center, w[0], h[0]), 1.3f);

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
        View v = eyeView(app, views[e], w[e], h[e]);
        app.renderer.draw(v);
        app.renderer.drawBackground(v, 9.f / 255, 11.f / 255, 16.f / 255);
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
      layerCount = 1;
    }
  }

  XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
  ei.displayTime = fs.predictedDisplayTime;
  ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
  ei.layerCount = layerCount;
  ei.layers = layers;
  xrEndFrame(app.session, &ei);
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

  bool ok = initXr(*app) && initActions(*app);
  if (ok && !app->renderer.init()) {
    LOGE("renderer: %s", app->renderer.error().c_str());
    ok = false;
  }
  if (ok) LOGI("renderer ready (framebuffer-fetch blending %d)", app->renderer.usesFetchBlend() ? 1 : 0);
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
  androidApp->activity->vm->DetachCurrentThread();
}
