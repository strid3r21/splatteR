package com.splatter.app

import android.app.NativeActivity
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import java.nio.ByteBuffer

/**
 * Quest: the splat in an immersive OpenXR session (native code in cpp/xr_main.cpp).
 * The 2D app downloads the splat first and hands it over through [pending].
 */
class SplatXrActivity : NativeActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        if (SplatViewerActivity.privateMode && Build.VERSION.SDK_INT >= 33) setRecentsScreenshotEnabled(false)
        System.loadLibrary("splatxr")
        pending?.let { nativeSetScene(it.buffer, it.size, it.camera) }
        pending = null
        super.onCreate(savedInstanceState)
    }

    override fun onStop() {
        super.onStop()
        // PIN lock: leaving the app from VR goes back through the lock screen
        if (SplatViewerActivity.privateMode && !isChangingConfigurations && !isFinishing) {
            SplatViewerActivity.lockOnReturn = true
            finish()
        }
    }

    class Scene(val buffer: ByteBuffer, val size: Int, val camera: FloatArray)

    companion object {
        @Volatile var pending: Scene? = null

        @JvmStatic external fun nativeSetScene(buffer: ByteBuffer, size: Int, camera: FloatArray)

        /** Meta Quest (or another Horizon OS headset). */
        fun isHeadset(): Boolean =
            Build.MANUFACTURER.equals("Oculus", true) || Build.MANUFACTURER.equals("Meta", true) ||
                Build.MODEL.contains("Quest", true)

        fun start(ctx: Context, scene: Scene) {
            pending = scene
            ctx.startActivity(
                Intent(ctx, SplatXrActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            )
        }
    }
}
