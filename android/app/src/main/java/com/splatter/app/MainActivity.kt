package com.splatter.app

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.AlertDialog
import android.app.DownloadManager
import android.content.ActivityNotFoundException
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.text.InputType
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.webkit.CookieManager
import android.webkit.JavascriptInterface
import android.webkit.PermissionRequest
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast

/**
 * splatteR for Android: the server's web app in a WebView, plus what a browser tab
 * can't do on a plain-HTTP home server: the camera app for photos and scans, file
 * picking, downloads, and remembering the server address.
 */
class MainActivity : Activity(), SensorEventListener {

    private lateinit var web: WebView
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var captureUri: Uri? = null
    private var pendingCameraAction: (() -> Unit)? = null
    private var pendingWebPermission: PermissionRequest? = null

    private val prefs by lazy { getSharedPreferences("splatter", Context.MODE_PRIVATE) }

    // Cardboard head tracking: latest device orientation as "w,x,y,z"
    private val sensors by lazy { getSystemService(SENSOR_SERVICE) as SensorManager }
    private var poseActive = false
    @Volatile private var latestPose = ""
    private val quat = FloatArray(4)

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        web = WebView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            setBackgroundColor(Color.parseColor("#090B10"))
        }
        // Android 15 draws apps under the status / navigation bars: keep the page clear
        // of them (and of the keyboard, which adjustResize no longer handles edge-to-edge)
        val root = FrameLayout(this).apply { setBackgroundColor(Color.parseColor("#090B10")) }
        root.addView(web)
        root.setOnApplyWindowInsetsListener { v, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            val ime = insets.getInsets(WindowInsets.Type.ime())
            v.setPadding(bars.left, bars.top, bars.right, maxOf(bars.bottom, ime.bottom))
            WindowInsets.CONSUMED
        }
        setContentView(root)

        web.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            databaseEnabled = true
            mediaPlaybackRequiresUserGesture = false
            mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            allowFileAccess = false
            loadWithOverviewMode = true
            useWideViewPort = true
            builtInZoomControls = false
            setSupportZoom(false)
            userAgentString = "$userAgentString SplatterApp/${appVersion()}"
        }
        CookieManager.getInstance().setAcceptCookie(true)
        web.addJavascriptInterface(Bridge(), "SplatterApp")
        web.webViewClient = Client()
        web.webChromeClient = Chrome()
        web.setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
            download(url, userAgent, contentDisposition, mimeType)
        }

        val server = prefs.getString(KEY_SERVER, null)
        if (savedInstanceState != null) {
            web.restoreState(savedInstanceState)
        } else if (server == null) {
            showWelcome()
            askServer(first = true)
        } else {
            web.loadUrl(server)
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        web.saveState(outState)
    }

    override fun onPause() {
        super.onPause()
        CookieManager.getInstance().flush() // stay logged in
        if (poseActive) sensors.unregisterListener(this)
    }

    override fun onResume() {
        super.onResume()
        if (poseActive) registerPose()
    }

    // ---------- Cardboard: head tracking + landscape fullscreen ----------

    private fun registerPose() {
        val s = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            ?: return
        sensors.registerListener(this, s, SensorManager.SENSOR_DELAY_GAME)
    }

    override fun onSensorChanged(event: SensorEvent) {
        SensorManager.getQuaternionFromVector(quat, event.values)
        latestPose = "${quat[0]},${quat[1]},${quat[2]},${quat[3]}"
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    private fun setCardboardMode(on: Boolean) {
        requestedOrientation =
            if (on) ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE else ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        window.insetsController?.let {
            if (on) {
                it.hide(WindowInsets.Type.systemBars())
                it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            } else {
                it.show(WindowInsets.Type.systemBars())
            }
        }
        if (on) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() {
        if (web.canGoBack()) web.goBack() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    private fun appVersion(): String = try {
        packageManager.getPackageInfo(packageName, 0).versionName ?: "1"
    } catch (_: Exception) {
        "1"
    }

    // ---------- server address ----------

    private fun normalize(input: String): String? {
        var s = input.trim()
        if (s.isEmpty()) return null
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "http://$s"
        s = s.trimEnd('/')
        val uri = Uri.parse(s)
        return if (uri.host.isNullOrEmpty()) null else "$s/"
    }

    private fun askServer(first: Boolean = false) {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
        }
        val hint = TextView(this).apply {
            text = "Address of your splatteR server, e.g. http://192.168.1.20:7077 or your Tailscale https:// address."
        }
        val input = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            setText(prefs.getString(KEY_SERVER, "http://"))
            setSelection(text.length)
        }
        box.addView(hint)
        box.addView(input)
        val dlg = AlertDialog.Builder(this)
            .setTitle("splatteR server")
            .setView(box)
            .setCancelable(!first)
            .setPositiveButton("Connect", null)
            .apply { if (!first) setNegativeButton("Cancel", null) }
            .create()
        dlg.setOnShowListener {
            dlg.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val url = normalize(input.text.toString())
                if (url == null) {
                    input.error = "Enter an address like http://192.168.1.20:7077"
                } else {
                    prefs.edit().putString(KEY_SERVER, url).apply()
                    dlg.dismiss()
                    web.clearHistory()
                    web.loadUrl(url)
                }
            }
        }
        dlg.show()
    }

    private fun showWelcome() {
        web.loadDataWithBaseURL(
            null,
            """<html><body style="background:#090B10;color:#A4B0C6;font-family:sans-serif;display:flex;
               align-items:center;justify-content:center;height:90vh;text-align:center">
               <div><h2 style="color:#F3F6FC">splatteR</h2><p>Connect to your splatteR server to start.</p></div>
               </body></html>""",
            "text/html", "utf-8", null
        )
    }

    private inner class Bridge {
        @JavascriptInterface
        fun changeServer() = runOnUiThread { askServer() }

        @JavascriptInterface
        fun server(): String = prefs.getString(KEY_SERVER, "") ?: ""

        @JavascriptInterface
        fun version(): String = appVersion()

        @JavascriptInterface
        fun startPose() = runOnUiThread {
            if (!poseActive) {
                poseActive = true
                latestPose = ""
                registerPose()
            }
        }

        @JavascriptInterface
        fun stopPose() = runOnUiThread {
            poseActive = false
            sensors.unregisterListener(this@MainActivity)
        }

        @JavascriptInterface
        fun pose(): String = latestPose

        @JavascriptInterface
        fun setCardboard(on: Boolean) = runOnUiThread { setCardboardMode(on) }
    }

    // ---------- navigation ----------

    private inner class Client : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            val target = request.url
            val home = Uri.parse(prefs.getString(KEY_SERVER, "") ?: "")
            if (target.host == home.host && target.port == home.port) return false
            // anything else (docs, GitHub, ...) opens in the browser
            return try {
                startActivity(Intent(Intent.ACTION_VIEW, target))
                true
            } catch (_: ActivityNotFoundException) {
                false
            }
        }

        override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
            if (!request.isForMainFrame) return
            AlertDialog.Builder(this@MainActivity)
                .setTitle("Can't reach the server")
                .setMessage("${request.url}\n\n${error.description}\n\nIs the server running and is the phone on the same network (or Tailscale)?")
                .setPositiveButton("Retry") { _, _ -> web.reload() }
                .setNeutralButton("Change server") { _, _ -> askServer() }
                .setCancelable(true)
                .show()
        }
    }

    // ---------- camera, files, permissions ----------

    private fun withCamera(action: () -> Unit) {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            action()
        } else {
            pendingCameraAction = action
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_CAMERA) return
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        val webReq = pendingWebPermission
        pendingWebPermission = null
        if (webReq != null) {
            if (granted) webReq.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) else webReq.deny()
        }
        val action = pendingCameraAction
        pendingCameraAction = null
        if (action != null) {
            if (granted) action() else {
                Toast.makeText(this, "Camera permission is needed to take photos or scans.", Toast.LENGTH_LONG).show()
                finishFileChooser(null)
            }
        }
    }

    /** A new gallery entry for the camera app to write into (kept in Pictures / Movies). */
    private fun newMediaUri(video: Boolean): Uri? {
        val stamp = java.text.SimpleDateFormat("yyyyMMdd-HHmmss", java.util.Locale.US).format(java.util.Date())
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, if (video) "splatter-scan-$stamp.mp4" else "splatter-$stamp.jpg")
            put(MediaStore.MediaColumns.MIME_TYPE, if (video) "video/mp4" else "image/jpeg")
            put(
                MediaStore.MediaColumns.RELATIVE_PATH,
                (if (video) Environment.DIRECTORY_MOVIES else Environment.DIRECTORY_PICTURES) + "/splatteR"
            )
        }
        val collection = if (video) MediaStore.Video.Media.EXTERNAL_CONTENT_URI else MediaStore.Images.Media.EXTERNAL_CONTENT_URI
        return try {
            contentResolver.insert(collection, values)
        } catch (_: Exception) {
            null
        }
    }

    private fun cameraIntent(video: Boolean): Intent? {
        val uri = newMediaUri(video) ?: return null
        captureUri = uri
        return Intent(if (video) MediaStore.ACTION_VIDEO_CAPTURE else MediaStore.ACTION_IMAGE_CAPTURE).apply {
            putExtra(MediaStore.EXTRA_OUTPUT, uri)
            addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
            if (video) {
                putExtra(MediaStore.EXTRA_DURATION_LIMIT, 30) // orbit videos are up to 30 s
                putExtra(MediaStore.EXTRA_VIDEO_QUALITY, 1)
            }
        }
    }

    private fun finishFileChooser(result: Array<Uri>?) {
        fileCallback?.onReceiveValue(result)
        fileCallback = null
    }

    private fun dropUnusedCapture() {
        captureUri?.let {
            try {
                contentResolver.delete(it, null, null)
            } catch (_: Exception) {
            }
        }
        captureUri = null
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_FILE) return
        var result: Array<Uri>? = null
        if (resultCode == RESULT_OK) {
            val clip = data?.clipData
            result = when {
                clip != null && clip.itemCount > 0 -> Array(clip.itemCount) { clip.getItemAt(it).uri }
                data?.data != null -> arrayOf(data.data!!)
                else -> null
            }
            val cap = captureUri
            if (result == null && cap != null && hasContent(cap)) {
                result = arrayOf(cap)
                captureUri = null // keep it: the photo / scan stays in the gallery
            }
        }
        if (result == null || captureUri != null) dropUnusedCapture()
        finishFileChooser(result)
    }

    private fun hasContent(uri: Uri): Boolean = try {
        contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length != 0L } ?: false
    } catch (_: Exception) {
        false
    }

    private inner class Chrome : WebChromeClient() {
        override fun onShowFileChooser(
            webView: WebView,
            callback: ValueCallback<Array<Uri>>,
            params: FileChooserParams
        ): Boolean {
            finishFileChooser(null)
            fileCallback = callback
            val types = params.acceptTypes.flatMap { it.split(",") }.map { it.trim().lowercase() }.filter { it.isNotEmpty() }
            val wantsVideo = types.isEmpty() || types.any { it.startsWith("video") || it in VIDEO_EXTS }
            val wantsImage = types.isEmpty() || types.any { it.startsWith("image") || it in IMAGE_EXTS }

            if (params.isCaptureEnabled && (wantsVideo || wantsImage)) {
                // "Scan with camera": straight to the camera app
                withCamera {
                    val intent = cameraIntent(video = wantsVideo)
                    if (intent == null) finishFileChooser(null) else launch(intent)
                }
                return true
            }

            val pick = try {
                params.createIntent()
            } catch (_: Exception) {
                Intent(Intent.ACTION_GET_CONTENT).apply { type = "*/*" }
            }
            pick.addCategory(Intent.CATEGORY_OPENABLE)
            val mimes = buildList {
                if (wantsImage) add("image/*")
                if (wantsVideo) add("video/*")
                if (types.any { it.endsWith("ply") }) add("application/octet-stream")
            }
            if (mimes.size > 1 || types.any { it.endsWith("ply") }) {
                pick.type = "*/*"
                if (!types.any { it.endsWith("ply") }) pick.putExtra(Intent.EXTRA_MIME_TYPES, mimes.toTypedArray())
            }
            val chooser = Intent.createChooser(pick, "Choose a photo or video")
            if (wantsImage || wantsVideo) {
                // offer "take a photo" / "record a video" next to the file picker
                withCamera {
                    val extra = listOfNotNull(
                        if (wantsImage) cameraIntent(video = false) else null,
                    )
                    if (extra.isNotEmpty()) chooser.putExtra(Intent.EXTRA_INITIAL_INTENTS, extra.toTypedArray())
                    launch(chooser)
                }
            } else {
                launch(chooser)
            }
            return true
        }

        override fun onPermissionRequest(request: PermissionRequest) {
            runOnUiThread {
                if (PermissionRequest.RESOURCE_VIDEO_CAPTURE !in request.resources) {
                    request.deny()
                    return@runOnUiThread
                }
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(arrayOf(PermissionRequest.RESOURCE_VIDEO_CAPTURE))
                } else {
                    pendingWebPermission = request
                    requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
                }
            }
        }

        // fullscreen video (the source-video preview)
        private var custom: View? = null
        override fun onShowCustomView(view: View, cb: CustomViewCallback) {
            custom = view
            (window.decorView as ViewGroup).addView(view, FrameLayout.LayoutParams(-1, -1))
        }

        override fun onHideCustomView() {
            custom?.let { (window.decorView as ViewGroup).removeView(it) }
            custom = null
        }
    }

    private fun launch(intent: Intent) {
        try {
            startActivityForResult(intent, REQ_FILE)
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(this, "No app found for this.", Toast.LENGTH_LONG).show()
            dropUnusedCapture()
            finishFileChooser(null)
        }
    }

    // ---------- downloads (.ply, logs) ----------

    private fun download(url: String, userAgent: String, contentDisposition: String?, mimeType: String?) {
        try {
            val name = URLUtil.guessFileName(url, contentDisposition, mimeType)
            val req = DownloadManager.Request(Uri.parse(url)).apply {
                CookieManager.getInstance().getCookie(url)?.let { addRequestHeader("Cookie", it) }
                addRequestHeader("User-Agent", userAgent)
                setTitle(name)
                setMimeType(mimeType)
                setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
                setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, "splatteR/$name")
            }
            (getSystemService(DOWNLOAD_SERVICE) as DownloadManager).enqueue(req)
            Toast.makeText(this, "Downloading $name", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Download failed: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    companion object {
        private const val KEY_SERVER = "server_url"
        private const val REQ_FILE = 41
        private const val REQ_CAMERA = 42
        private val VIDEO_EXTS = setOf(".mp4", ".mov", ".m4v", ".webm", ".mkv")
        private val IMAGE_EXTS = setOf(".png", ".jpg", ".jpeg", ".webp")
    }
}
