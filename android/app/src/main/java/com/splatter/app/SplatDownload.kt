package com.splatter.app

import android.webkit.CookieManager
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Downloads a scene's SV16 splat (with the web view's login cookie) into a direct buffer. */
object SplatDownload {
    class Cancelled : Exception("cancelled")

    /** Blocking; call off the main thread. Returns the buffer (position 0) and its size. */
    fun fetch(url: String, isCancelled: () -> Boolean, onProgress: (Int) -> Unit): Pair<ByteBuffer, Int> {
        val conn = URL(url).openConnection() as HttpURLConnection
        CookieManager.getInstance().getCookie(url)?.let { conn.setRequestProperty("Cookie", it) }
        conn.connectTimeout = 15000
        conn.readTimeout = 60000
        if (conn.responseCode != 200) throw RuntimeException("the server answered ${conn.responseCode}")
        val total = conn.contentLengthLong
        conn.inputStream.use { input ->
            if (total <= 0) {
                val arr = input.readBytes()
                val buf = ByteBuffer.allocateDirect(arr.size).order(ByteOrder.LITTLE_ENDIAN).put(arr)
                buf.rewind()
                return buf to arr.size
            }
            val buf = ByteBuffer.allocateDirect(total.toInt()).order(ByteOrder.LITTLE_ENDIAN)
            val chunk = ByteArray(1 shl 16)
            var got = 0L
            var lastPct = -1
            while (true) {
                if (isCancelled()) throw Cancelled()
                val n = input.read(chunk)
                if (n < 0) break
                buf.put(chunk, 0, n)
                got += n
                val pct = (got * 100 / total).toInt()
                if (pct != lastPct) {
                    lastPct = pct
                    onProgress(pct)
                }
            }
            val size = buf.position()
            buf.rewind()
            return buf to size
        }
    }
}
