package com.splatter.app

import java.nio.ByteBuffer

/** The native GPU-sorted splat renderer (app/src/main/cpp). Call only on the GL thread. */
object NativeSplat {
    init {
        System.loadLibrary("splatviewer")
    }

    @JvmStatic external fun create(): Long
    @JvmStatic external fun destroy(handle: Long)
    @JvmStatic external fun error(handle: Long): String
    @JvmStatic external fun load(handle: Long, data: ByteBuffer, size: Int, logScaleMin: Float, logScaleRange: Float): Boolean
    @JvmStatic external fun count(handle: Long): Int
    @JvmStatic external fun bounds(handle: Long, out: FloatArray)
    @JvmStatic external fun render(handle: Long, view: FloatArray, width: Int, height: Int, fy: Float, r: Float, g: Float, b: Float)
}
