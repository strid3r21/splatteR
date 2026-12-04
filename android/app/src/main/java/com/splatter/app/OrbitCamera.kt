package com.splatter.app

import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Orbit camera for any world up vector, the same as the web viewer's (FastSplatView):
 * one finger orbits, pinch zooms (and keeps moving forward past the target), two fingers pan.
 * Produces world -> OpenCV-camera view matrices (+x right, +y down, +z forward).
 */
class OrbitCamera(private val fovY: Float) {
    private var target = floatArrayOf(0f, 0f, 2f)
    private var dist = 2f
    private var yaw = 0f
    private var pitch = 0f
    private var f0 = floatArrayOf(0f, 0f, 1f)
    private var up = floatArrayOf(0f, -1f, 0f)
    private var homeDist = 2f
    var maxDistance = 0f

    fun home(pos: FloatArray, lookAt: FloatArray, upIn: FloatArray) {
        up = norm(upIn)
        val d = sub(lookAt, pos)
        dist = max(len(d), 1e-3f)
        val dir = mul(d, 1f / dist)
        pitch = asin(dot(dir, up).coerceIn(-1f, 1f))
        var f = sub(dir, mul(up, dot(dir, up)))
        if (len(f) < 1e-4f) f = if (kotlin.math.abs(up[2]) < 0.9f) cross(up, floatArrayOf(0f, 0f, 1f)) else cross(up, floatArrayOf(1f, 0f, 0f))
        f0 = norm(f)
        target = lookAt.copyOf()
        yaw = 0f
        homeDist = dist
    }

    private fun basis(): Array<FloatArray> {
        val negUp = mul(up, -1f)
        val r0 = norm(cross(negUp, f0))
        val cp = cos(pitch)
        val fwd = norm(add(add(mul(f0, cp * cos(yaw)), mul(r0, cp * sin(yaw))), mul(up, sin(pitch))))
        val right = norm(cross(negUp, fwd))
        val down = cross(fwd, right)
        val pos = sub(target, mul(fwd, dist))
        return arrayOf(pos, fwd, right, down)
    }

    fun viewMatrix(out: FloatArray) {
        val (pos, fwd, right, down) = basis()
        out[0] = right[0]; out[1] = down[0]; out[2] = fwd[0]; out[3] = 0f
        out[4] = right[1]; out[5] = down[1]; out[6] = fwd[1]; out[7] = 0f
        out[8] = right[2]; out[9] = down[2]; out[10] = fwd[2]; out[11] = 0f
        out[12] = -dot(right, pos); out[13] = -dot(down, pos); out[14] = -dot(fwd, pos); out[15] = 1f
    }

    fun rotate(dx: Float, dy: Float, viewHeight: Int) {
        val k = (2 * Math.PI.toFloat()) / max(viewHeight, 1)
        yaw += dx * k * 0.5f
        pitch = (pitch - dy * k * 0.5f).coerceIn(-1.5f, 1.5f)
    }

    fun pan(dx: Float, dy: Float, viewHeight: Int) {
        val b = basis()
        val k = (dist * 2 * tan(fovY / 2)) / max(viewHeight, 1)
        target = sub(target, add(mul(b[2], dx * k), mul(b[3], dy * k)))
    }

    fun zoom(factor: Float) {
        val maxD = max(maxDistance, homeDist * 8)
        val minD = homeDist * 0.05f
        val next = dist * factor
        if (next < minD) {
            val fwd = basis()[1]
            target = add(target, mul(fwd, dist - next)) // keep moving forward into the scene
        } else {
            dist = min(maxD, next)
        }
    }

    private companion object {
        fun sub(a: FloatArray, b: FloatArray) = floatArrayOf(a[0] - b[0], a[1] - b[1], a[2] - b[2])
        fun add(a: FloatArray, b: FloatArray) = floatArrayOf(a[0] + b[0], a[1] + b[1], a[2] + b[2])
        fun mul(a: FloatArray, s: Float) = floatArrayOf(a[0] * s, a[1] * s, a[2] * s)
        fun dot(a: FloatArray, b: FloatArray) = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        fun cross(a: FloatArray, b: FloatArray) =
            floatArrayOf(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
        fun len(a: FloatArray) = sqrt(dot(a, a))
        fun norm(a: FloatArray): FloatArray {
            val l = len(a)
            return if (l > 0f) mul(a, 1f / l) else a
        }
    }
}
