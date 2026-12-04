package com.splatter.app

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import java.nio.ByteBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.concurrent.thread
import kotlin.math.tan

/**
 * Native splat viewer for phones: the scene's compact SV16 splat drawn by the GPU-sorted
 * renderer (app/src/main/cpp) at full quality. Opened from the web UI ("Smooth view").
 */
class SplatViewerActivity : Activity() {

    /** One photo splat: its SV16 address and start camera (scene coordinates). */
    class Item(val url: String, val pos: FloatArray, val look: FloatArray, val up: FloatArray, val maxDist: Float)

    private lateinit var surface: GLSurfaceView
    private lateinit var status: TextView
    private val camera = OrbitCamera(FOV_Y)
    private val view = FloatArray(16)
    @Volatile private var pending: ByteBuffer? = null
    @Volatile private var pendingSize = 0
    @Volatile private var closed = false
    private var handle = 0L
    private var items: List<Item> = emptyList()
    private var index = 0
    @Volatile private var loadToken = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (privateMode && Build.VERSION.SDK_INT >= 33) setRecentsScreenshotEnabled(false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        items = shared ?: return finish()
        index = intent.getIntExtra(EXTRA_INDEX, 0).coerceIn(0, items.size - 1)
        homeCamera()
        surface = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 0, 0)
            preserveEGLContextOnPause = true
            setRenderer(Renderer())
            renderMode = GLSurfaceView.RENDERMODE_WHEN_DIRTY
        }
        val root = FrameLayout(this).apply { setBackgroundColor(BG) }
        root.addView(surface, FrameLayout.LayoutParams(-1, -1))
        status = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 14f
            setPadding(dp(14), dp(8), dp(14), dp(8))
            background = pill()
            text = "Loading splat..."
        }
        root.addView(status, FrameLayout.LayoutParams(-2, -2, Gravity.CENTER))
        val bar = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        bar.addView(button("✕") { finish() })
        bar.addView(button("⟲") {
            homeCamera()
            surface.requestRender()
        })
        if (items.size > 1) {
            // next / previous splat in the list it was opened from
            root.addView(button("‹") { step(-1) }, FrameLayout.LayoutParams(dp(44), dp(64), Gravity.START or Gravity.CENTER_VERTICAL).apply {
                marginStart = dp(8)
            })
            root.addView(button("›") { step(1) }, FrameLayout.LayoutParams(dp(44), dp(64), Gravity.END or Gravity.CENTER_VERTICAL).apply {
                marginEnd = dp(8)
            })
        }
        root.addView(bar, FrameLayout.LayoutParams(-2, -2, Gravity.TOP or Gravity.END).apply {
            setMargins(dp(10), dp(10), dp(10), dp(10))
        })
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars())
            v.setPadding(0, bars.top, 0, bars.bottom)
            android.view.WindowInsets.CONSUMED
        }
        setContentView(root)
        setupTouch()
        download(items[index].url)
    }

    private fun homeCamera() {
        val it = items[index]
        camera.home(it.pos, it.look, it.up)
        camera.maxDistance = it.maxDist
    }

    private fun step(delta: Int) {
        index = ((index + delta) % items.size + items.size) % items.size
        status.visibility = View.VISIBLE
        status.text = "Loading splat..."
        download(items[index].url)
    }

    override fun onPause() {
        super.onPause()
        surface.onPause()
    }

    override fun onResume() {
        super.onResume()
        surface.onResume()
    }

    override fun onStop() {
        super.onStop()
        // PIN lock: leaving the app from here goes back through the lock screen
        if (privateMode && !isChangingConfigurations && !isFinishing) {
            lockOnReturn = true
            finish()
        }
    }

    override fun onDestroy() {
        closed = true
        val h = handle
        handle = 0
        if (h != 0L) surface.queueEvent { NativeSplat.destroy(h) }
        super.onDestroy()
    }

    // ---------- loading ----------

    private fun download(url: String) {
        val token = ++loadToken
        thread(name = "splat-download") { fetchInto(url, token) }
    }

    private fun fetchInto(url: String, token: Int) {
        try {
            // a newer step cancels this download
            val (bytes, size) = SplatDownload.fetch(url, { closed || token != loadToken }) { pct ->
                runOnUiThread { status.text = "Loading splat... $pct%" }
            }
            if (closed || token != loadToken) return
            runOnUiThread { homeCamera() }
            pendingSize = size
            pending = bytes
            runOnUiThread { status.text = "Preparing..." }
            surface.requestRender()
        } catch (_: SplatDownload.Cancelled) {
        } catch (e: Exception) {
            runOnUiThread { status.text = "Could not load the splat: ${e.message}" }
        }
    }

    // ---------- drawing ----------

    private inner class Renderer : GLSurfaceView.Renderer {
        private var w = 1
        private var h = 1

        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            if (handle == 0L) {
                handle = NativeSplat.create()
                if (handle == 0L) {
                    val err = NativeSplat.error(0)
                    runOnUiThread { status.text = "This device's GPU can't run the native viewer: $err" }
                }
            }
        }

        override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
            w = width
            h = height
        }

        override fun onDrawFrame(gl: GL10?) {
            val hd = handle
            if (hd == 0L) return
            pending?.let { buf ->
                pending = null
                val ok = NativeSplat.load(hd, buf, pendingSize, -10f, 13f)
                val n = NativeSplat.count(hd)
                runOnUiThread {
                    if (ok) {
                        status.visibility = View.GONE
                    } else {
                        status.text = "Could not show the splat: ${NativeSplat.error(hd)}"
                    }
                }
                if (!ok || n == 0) return
            }
            camera.viewMatrix(view)
            val fy = 0.5f * h / tan(0.5f * FOV_Y)
            NativeSplat.render(hd, view, w, h, fy, BG_R, BG_G, BG_B)
        }
    }

    // ---------- touch: one finger orbits, pinch zooms, two fingers pan ----------

    private fun setupTouch() {
        var lastX = 0f
        var lastY = 0f
        var lastFocusX = 0f
        var lastFocusY = 0f
        var multi = false
        val scale = ScaleGestureDetector(this, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(d: ScaleGestureDetector): Boolean {
                if (d.scaleFactor > 0f) camera.zoom(1f / d.scaleFactor)
                return true
            }
        })
        surface.setOnTouchListener { _, e ->
            scale.onTouchEvent(e)
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    lastX = e.x
                    lastY = e.y
                    multi = false
                }
                MotionEvent.ACTION_POINTER_DOWN -> {
                    multi = true
                    lastFocusX = focusX(e)
                    lastFocusY = focusY(e)
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    // the remaining finger continues without a jump
                    val keep = if (e.actionIndex == 0) 1 else 0
                    lastX = e.getX(keep)
                    lastY = e.getY(keep)
                    if (e.pointerCount - 1 < 2) multi = false
                    lastFocusX = focusX(e)
                    lastFocusY = focusY(e)
                }
                MotionEvent.ACTION_MOVE -> {
                    if (e.pointerCount >= 2) {
                        val fx = focusX(e)
                        val fy = focusY(e)
                        camera.pan(fx - lastFocusX, fy - lastFocusY, surface.height)
                        lastFocusX = fx
                        lastFocusY = fy
                    } else if (!multi) {
                        camera.rotate(e.x - lastX, e.y - lastY, surface.height)
                        lastX = e.x
                        lastY = e.y
                    }
                }
            }
            surface.requestRender()
            true
        }
    }

    private fun focusX(e: MotionEvent): Float {
        var s = 0f
        var n = 0
        for (i in 0 until e.pointerCount) {
            if (e.actionMasked == MotionEvent.ACTION_POINTER_UP && i == e.actionIndex) continue
            s += e.getX(i); n++
        }
        return if (n > 0) s / n else 0f
    }

    private fun focusY(e: MotionEvent): Float {
        var s = 0f
        var n = 0
        for (i in 0 until e.pointerCount) {
            if (e.actionMasked == MotionEvent.ACTION_POINTER_UP && i == e.actionIndex) continue
            s += e.getY(i); n++
        }
        return if (n > 0) s / n else 0f
    }

    // ---------- small UI helpers ----------

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun pill() = GradientDrawable().apply {
        cornerRadius = dp(18).toFloat()
        setColor(Color.argb(210, 16, 20, 29))
        setStroke(dp(1), Color.argb(60, 255, 255, 255))
    }

    private fun button(label: String, onClick: () -> Unit) = TextView(this).apply {
        text = label
        textSize = 18f
        setTextColor(Color.WHITE)
        gravity = Gravity.CENTER
        background = pill()
        layoutParams = LinearLayout.LayoutParams(dp(44), dp(44)).apply { marginStart = dp(8) }
        setOnClickListener { onClick() }
    }

    companion object {
        private const val FOV_Y = (50.0 * Math.PI / 180.0).toFloat() // same as the web viewer
        private val BG = Color.parseColor("#090B10")
        private const val BG_R = 9f / 255f
        private const val BG_G = 11f / 255f
        private const val BG_B = 16f / 255f
        const val EXTRA_INDEX = "index"

        /** the PIN lock is on (set from the web page) */
        @Volatile var privateMode = false
        /** the app was left from the native viewer: lock when MainActivity is back */
        @Volatile var lockOnReturn = false

        /** the list being viewed (set just before the activity starts) */
        @Volatile private var shared: List<Item>? = null

        fun intent(ctx: Context, items: List<Item>, index: Int): Intent {
            shared = items
            return Intent(ctx, SplatViewerActivity::class.java).putExtra(EXTRA_INDEX, index)
        }
    }
}
