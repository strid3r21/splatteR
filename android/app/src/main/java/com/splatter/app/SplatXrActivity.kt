package com.splatter.app

import android.app.NativeActivity
import android.content.Context
import android.content.Intent
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs

/**
 * Quest: photo splats and 3D videos in an immersive OpenXR session (native code in
 * cpp/xr_main.cpp). The 2D app downloads the first scene and hands it over through
 * [pending]; next / previous photos are downloaded from here while the current one stays up.
 */
class SplatXrActivity : NativeActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        if (SplatViewerActivity.privateMode && Build.VERSION.SDK_INT >= 33) setRecentsScreenshotEnabled(false)
        Log.i("splatter-xr", "VR activity starting: ${pending?.javaClass?.simpleName ?: "no scene"}")
        System.loadLibrary("splatxr")
        current = this
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE)
        nativeSetPassthrough(prefs.getBoolean(KEY_PASSTHROUGH, false))
        when (val p = pending) {
            is Photo -> {
                photos = p
                val item = p.items[p.index]
                nativeSetPhoto(p.buffer, p.size, item.camera, loadPin(item.url))
            }
            is Video -> {
                video = p
                p.audio?.let { prepareAudio(it) }
                nativeSetVideo(
                    p.frames, p.staticPart, p.fps, p.logScaleMin, p.logScaleRange, VIDEO_CAMERA, p.audio != null,
                    loadPin(p.key),
                )
            }
            null -> {}
        }
        pending = null
        super.onCreate(savedInstanceState)
    }

    override fun onStop() {
        super.onStop()
        player?.pause()
        // PIN lock: leaving the app from VR goes back through the lock screen
        if (SplatViewerActivity.privateMode && !isChangingConfigurations && !isFinishing) {
            SplatViewerActivity.lockOnReturn = true
            finish()
        }
    }

    override fun onDestroy() {
        player?.release()
        player = null
        if (current === this) current = null
        super.onDestroy() // the native thread has finished after this
        nativeClear() // drop native references to the frames so they can be freed
        video = null
    }

    // ---------- sound ----------

    private var player: MediaPlayer? = null
    private var playerReady = false

    private fun prepareAudio(file: File) {
        try {
            player = MediaPlayer().apply {
                setDataSource(file.absolutePath)
                isLooping = false
                setOnPreparedListener { playerReady = true }
                prepareAsync()
            }
        } catch (e: Exception) {
            Log.w("splatter-xr", "no sound: ${e.message}")
        }
    }

    /** Called (via [onNativeAudio]) about twice a second and on every play / pause / seek / mute. */
    private fun syncAudio(playing: Boolean, t: Float, muted: Boolean) {
        val p = player ?: return
        if (!playerReady) return
        try {
            if (!playing || muted) {
                if (p.isPlaying) p.pause()
                return
            }
            val ms = (t * 1000).toInt()
            if (!p.isPlaying) {
                p.seekTo(ms)
                p.start()
            } else if (abs(p.currentPosition - ms) > 250) {
                p.seekTo(ms) // drifted, looped or scrubbed
            }
        } catch (e: IllegalStateException) {
            Log.w("splatter-xr", "sound: ${e.message}")
        }
    }

    // ---------- next / previous photo ----------

    @Volatile private var stepping = false

    private fun step(delta: Int) {
        val list = photos ?: return
        if (stepping || list.items.size < 2) return
        stepping = true
        val index = ((list.index + delta) % list.items.size + list.items.size) % list.items.size
        val item = list.items[index]
        Thread {
            try {
                val (buf, size) = SplatDownload.fetch(item.url, { isFinishing }) {}
                photos = Photo(list.items, index, buf, size)
                nativeSetPhoto(buf, size, item.camera, loadPin(item.url))
            } catch (e: Exception) {
                Log.w("splatter-xr", "could not load the next splat: ${e.message}")
            } finally {
                stepping = false
            }
        }.start()
    }

    private var photos: Photo? = null
    private var video: Video? = null

    // ---------- placement in the room (mixed reality) ----------

    private lateinit var prefs: android.content.SharedPreferences

    /** the scene on screen now: its pin is stored under this */
    private fun currentKey(): String? = photos?.let { it.items[it.index].url } ?: video?.key

    private fun loadPin(key: String): FloatArray? =
        prefs.getString(PIN_PREFIX + key, null)?.split(',')?.mapNotNull { it.toFloatOrNull() }
            ?.takeIf { it.size == 16 }?.toFloatArray()

    private fun savePin(m: FloatArray?) {
        val key = currentKey() ?: return
        prefs.edit().apply {
            if (m == null) remove(PIN_PREFIX + key) else putString(PIN_PREFIX + key, m.joinToString(","))
        }.apply()
    }

    // ---------- hand-over types ----------

    sealed class Scene
    class PhotoItem(val url: String, val camera: FloatArray)
    class Photo(val items: List<PhotoItem>, val index: Int, val buffer: ByteBuffer, val size: Int) : Scene()
    class Video(
        val frames: Array<ByteBuffer>,
        val staticPart: ByteBuffer?,
        val fps: Float,
        val logScaleMin: Float,
        val logScaleRange: Float,
        val audio: File?,
        /** the manifest url: the key for this video's saved placement */
        val key: String,
    ) : Scene()

    companion object {
        /** 3D videos: the clip's camera at the origin looking down +z, image "up" = -y */
        private val VIDEO_CAMERA = floatArrayOf(0f, 0f, 0f, 0f, 0f, 1f, 0f, -1f, 0f)

        private const val PREFS = "splatter_xr"
        private const val KEY_PASSTHROUGH = "passthrough"
        private const val PIN_PREFIX = "pin:"

        @Volatile var pending: Scene? = null
        @Volatile private var current: SplatXrActivity? = null

        @JvmStatic external fun nativeClear()
        @JvmStatic external fun nativeSetPhoto(buffer: ByteBuffer, size: Int, camera: FloatArray, pin: FloatArray?)
        @JvmStatic external fun nativeSetVideo(
            frames: Array<ByteBuffer>, staticPart: ByteBuffer?, fps: Float, logScaleMin: Float, logScaleRange: Float,
            camera: FloatArray, hasAudio: Boolean, pin: FloatArray?,
        )
        @JvmStatic external fun nativeSetPassthrough(on: Boolean)

        /** native: the user placed the scene somewhere in the room (null: back to default) */
        @JvmStatic fun onNativePlacement(m: FloatArray?) {
            val copy = m?.copyOf()
            current?.let { a -> a.runOnUiThread { a.savePin(copy) } }
        }

        /** native: passthrough switched on / off (remembered for next time) */
        @JvmStatic fun onNativePassthrough(on: Boolean) {
            current?.let { a -> a.runOnUiThread { a.prefs.edit().putBoolean(KEY_PASSTHROUGH, on).apply() } }
        }

        /** native: a trigger asked for the next (+1) or previous (-1) photo */
        @JvmStatic fun onNativeStep(delta: Int) {
            current?.let { a -> a.runOnUiThread { a.step(delta) } }
        }

        /** native: where the video's sound should be */
        @JvmStatic fun onNativeAudio(playing: Boolean, t: Float, muted: Boolean) {
            current?.let { a -> a.runOnUiThread { a.syncAudio(playing, t, muted) } }
        }

        /** Meta Quest (or another Horizon OS headset). */
        fun isHeadset(): Boolean =
            Build.MANUFACTURER.equals("Oculus", true) || Build.MANUFACTURER.equals("Meta", true) ||
                Build.MODEL.contains("Quest", true)

        fun start(ctx: Context, scene: Scene) {
            pending = scene
            ctx.startActivity(Intent(ctx, SplatXrActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        }
    }
}
