package com.splatter.app

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Headsets without a working adb connection: on every start, save the app's recent log and
 * why it last exited (crash, native crash, ...) to Download/splatter2-log.txt, which can be
 * copied off over USB file transfer.
 */
object CrashLog {
    private const val NAME = "splatter2-log.txt"

    fun export(ctx: Context) {
        val app = ctx.applicationContext
        Thread {
            try {
                write(app, collect(app))
            } catch (e: Throwable) {
                Log.w("splatter", "could not save the log: ${e.message}")
            }
        }.start()
    }

    private fun collect(ctx: Context): String {
        val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        val sb = StringBuilder()
        val info = ctx.packageManager.getPackageInfo(ctx.packageName, 0)
        sb.append("splatter log, ${fmt.format(Date())}\n")
        sb.append("app ${ctx.packageName} ${info.versionName} (${info.longVersionCode}), ")
        sb.append("${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE} (SDK ${Build.VERSION.SDK_INT})\n\n")

        if (Build.VERSION.SDK_INT >= 30) {
            val am = ctx.getSystemService(ActivityManager::class.java)
            sb.append("=== recent exits ===\n")
            for (e in am.getHistoricalProcessExitReasons(ctx.packageName, 0, 5)) {
                sb.append("${fmt.format(Date(e.timestamp))} reason=${reason(e.reason)} status=${e.status} ")
                sb.append("process=${e.processName} ${e.description ?: ""}\n")
                if (e.reason == ApplicationExitInfo.REASON_CRASH_NATIVE || e.reason == ApplicationExitInfo.REASON_ANR) {
                    // native crashes: the tombstone (protobuf); its readable strings hold the backtrace
                    val bytes = try { e.traceInputStream?.use { it.readBytes() } } catch (_: Exception) { null }
                    if (bytes != null) sb.append(printable(bytes)).append("\n")
                }
            }
            sb.append("\n")
        }

        val xr = java.io.File(ctx.filesDir, "xr-log.txt")
        if (xr.isFile) {
            sb.append("=== last VR session (${fmt.format(Date(xr.lastModified()))}) ===\n")
            sb.append(xr.readText().takeLast(200_000)).append("\n")
        }

        sb.append("=== logcat ===\n")
        val proc = Runtime.getRuntime().exec(arrayOf("logcat", "-d", "-v", "threadtime", "-t", "5000"))
        sb.append(proc.inputStream.bufferedReader().readText())
        proc.waitFor()
        return sb.toString()
    }

    private fun reason(r: Int) = when (r) {
        ApplicationExitInfo.REASON_CRASH -> "CRASH(java)"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH_NATIVE"
        ApplicationExitInfo.REASON_ANR -> "ANR"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY"
        ApplicationExitInfo.REASON_EXIT_SELF -> "EXIT_SELF"
        ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "USER_REQUESTED"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE_RESOURCE_USAGE"
        else -> r.toString()
    }

    /** Runs of 4+ printable characters, one per line (like `strings`). */
    private fun printable(b: ByteArray): String {
        val out = StringBuilder()
        val run = StringBuilder()
        for (x in b) {
            val c = x.toInt() and 0xff
            if (c in 32..126) run.append(c.toChar())
            else {
                if (run.length >= 4) out.append("  ").append(run).append('\n')
                run.setLength(0)
            }
        }
        if (run.length >= 4) out.append("  ").append(run).append('\n')
        return out.toString()
    }

    private fun write(ctx: Context, text: String) {
        val resolver = ctx.contentResolver
        val collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI
        // replace our previous copy (an app only sees its own files here)
        resolver.delete(collection, "${MediaStore.MediaColumns.DISPLAY_NAME}=?", arrayOf(NAME))
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, NAME)
            put(MediaStore.MediaColumns.MIME_TYPE, "text/plain")
            put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
        }
        val uri = resolver.insert(collection, values) ?: return
        resolver.openOutputStream(uri)?.use { it.write(text.toByteArray()) }
    }
}
