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
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.text.InputType
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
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
import java.io.File
import java.nio.ByteBuffer

/**
 * splatteR for Android: the server's web app in a WebView, plus what a browser tab
 * can't do on a plain-HTTP home server: the camera app for photos and scans, file
 * picking, downloads, and remembering the server address.
 */
class MainActivity : Activity() {

    private lateinit var web: WebView
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var captureUri: Uri? = null
    private var pendingCameraAction: (() -> Unit)? = null
    private var pendingWebPermission: PermissionRequest? = null

    private val prefs by lazy { getSharedPreferences("splatter", Context.MODE_PRIVATE) }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Headsets: the last run's log (and why it ended) to Download/ for USB file transfer
        if (BuildConfig.NATIVE_VIEWER && SplatXrActivity.isHeadset()) CrashLog.export(this)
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
        isResumed = false
        CookieManager.getInstance().flush() // stay logged in
        // PIN lock: cover the app before Android snapshots it for the recent-apps list.
        // Not while our own camera / file picker is up (that returns to the same screen).
        if (launchingViewer) {
            launchingViewer = false // going to our own native viewer, not leaving the app
        } else if (fileCallback == null && pendingCameraAction == null && pendingWebPermission == null) {
            web.evaluateJavascript("window.splatterLock && window.splatterLock()", null)
        }
    }

    private var isResumed = false
    private var pendingLoadError: String? = null

    private fun showLoadError(msg: String) {
        if (isFinishing || isDestroyed) return
        AlertDialog.Builder(this)
            .setTitle("Can't reach the server")
            .setMessage(msg)
            .setPositiveButton("Retry") { _, _ -> web.reload() }
            .setNeutralButton("Change server") { _, _ -> askServer() }
            .setCancelable(true)
            .show()
    }

    override fun onResume() {
        super.onResume()
        isResumed = true
        pendingLoadError?.let {
            pendingLoadError = null
            showLoadError(it)
        }
        if (SplatViewerActivity.lockOnReturn) {
            SplatViewerActivity.lockOnReturn = false
            web.evaluateJavascript("window.splatterLock && window.splatterLock()", null)
        }
    }

    private var launchingViewer = false

    /** A cancellable progress dialog; returns (set text, is-cancelled, dismiss). */
    private fun progressDialog(title: String): Triple<(String) -> Unit, () -> Boolean, () -> Unit> {
        var cancelled = false
        val text = TextView(this).apply {
            val pad = (20 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad, pad, pad)
            text = "Loading..."
        }
        val dlg = AlertDialog.Builder(this)
            .setTitle(title)
            .setView(text)
            .setNegativeButton("Cancel") { _, _ -> cancelled = true }
            .setOnCancelListener { cancelled = true }
            .show()
        return Triple({ msg -> runOnUiThread { text.text = msg } }, { cancelled }, { runOnUiThread { dlg.dismiss() } })
    }

    /** Quest: download the photo splat, then go immersive (triggers step through `items`). */
    private fun openPhotosInVr(items: List<SplatViewerActivity.Item>, index: Int) {
        val (say, cancelled, dismiss) = progressDialog("Opening in VR")
        Thread {
            try {
                val item = items[index]
                val (buf, size) = SplatDownload.fetch(item.url, cancelled) { pct -> say("Loading splat... $pct%") }
                dismiss()
                val xrItems = items.map { SplatXrActivity.PhotoItem(it.url, it.pos + it.look + it.up) }
                runOnUiThread {
                    if (cancelled()) return@runOnUiThread
                    launchingViewer = true
                    SplatXrActivity.start(this, SplatXrActivity.Photo(xrItems, index, buf, size))
                }
            } catch (_: SplatDownload.Cancelled) {
                dismiss()
            } catch (e: Exception) {
                dismiss()
                runOnUiThread { Toast.makeText(this, "Could not load the splat: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }.start()
    }

    /** Quest: download a 3D video (every frame, the static scene and the sound), then go immersive. */
    private fun openVideoInVr(manifestUrl: String) {
        val (say, cancelled, dismiss) = progressDialog("Opening 3D video in VR")
        Thread {
            try {
                val base = manifestUrl.substringBeforeLast('/') + "/"
                val (mbuf, msize) = SplatDownload.fetch(manifestUrl, cancelled) {}
                val bytes = ByteArray(msize).also { mbuf.get(it) }
                val man = org.json.JSONObject(String(bytes, Charsets.UTF_8))
                val names = man.getJSONArray("frames")
                val n = names.length()
                val counts = man.optJSONArray("splat_counts")
                var total = 0L
                for (k in 0 until n) total += 32 + 16L * (counts?.optLong(k) ?: 0L)
                if (total > 2_500_000_000L) throw RuntimeException("this video is too big for the headset (${total / 1_000_000} MB)")
                val staticName = man.optString("static", "")
                val staticBuf = if (staticName.isNotEmpty()) SplatDownload.fetch(base + staticName, cancelled) {}.first else null
                // frames, a few at a time
                val frames = arrayOfNulls<ByteBuffer>(n)
                val next = java.util.concurrent.atomic.AtomicInteger(0)
                val done = java.util.concurrent.atomic.AtomicInteger(0)
                var failure: Exception? = null
                val workers = (0 until 6).map {
                    Thread {
                        try {
                            while (failure == null && !cancelled()) {
                                val k = next.getAndIncrement()
                                if (k >= n) break
                                frames[k] = SplatDownload.fetch(base + names.getString(k), cancelled) {}.first
                                val d = done.incrementAndGet()
                                if (d % 4 == 0 || d == n) say("Loading frames $d / $n")
                            }
                        } catch (e: Exception) {
                            failure = e
                        }
                    }.apply { start() }
                }
                workers.forEach { it.join() }
                failure?.let { throw it }
                if (cancelled()) throw SplatDownload.Cancelled()
                // the clip's sound, if it has one
                val audioName = man.optString("audio", "")
                val audioFile = if (audioName.isNotEmpty()) {
                    say("Loading sound...")
                    try {
                        val (abuf, asize) = SplatDownload.fetch(base + audioName, cancelled) {}
                        File(cacheDir, "vr-audio.m4a").apply {
                            outputStream().channel.use { ch -> abuf.limit(asize); ch.write(abuf) }
                        }
                    } catch (e: SplatDownload.Cancelled) {
                        throw e
                    } catch (_: Exception) {
                        null
                    }
                } else null
                dismiss()
                val lsMin = man.optDouble("log_scale_min", -10.0).toFloat()
                val lsMax = man.optDouble("log_scale_max", 3.0).toFloat()
                val scene = SplatXrActivity.Video(
                    frames.map { it!! }.toTypedArray(), staticBuf, man.optDouble("fps", 24.0).toFloat(),
                    lsMin, lsMax - lsMin, audioFile, manifestUrl,
                )
                runOnUiThread {
                    launchingViewer = true
                    SplatXrActivity.start(this, scene)
                }
            } catch (_: SplatDownload.Cancelled) {
                dismiss()
            } catch (e: Exception) {
                dismiss()
                runOnUiThread { Toast.makeText(this, "Could not load the 3D video: ${e.message}", Toast.LENGTH_LONG).show() }
            }
        }.start()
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

        /** PIN lock on: keep the app's contents out of the recent-apps preview (Android 13+). */
        @JavascriptInterface
        fun setPrivate(on: Boolean) = runOnUiThread {
            SplatViewerActivity.privateMode = on
            if (Build.VERSION.SDK_INT >= 33) setRecentsScreenshotEnabled(!on)
        }

        /** Running on a Quest: the native viewer opens in immersive VR. */
        @JavascriptInterface
        fun headset(): Boolean = BuildConfig.NATIVE_VIEWER && SplatXrActivity.isHeadset()

        /** Native viewer is available (GPU-sorted splats, full quality). */
        @JavascriptInterface
        fun nativeViewer(): Boolean = BuildConfig.NATIVE_VIEWER

        /**
         * Open a photo splat in the native viewer. json: {url, pos?, look?, up?, maxDist?}
         * with `url` the scene's absolute splat.sv16 address (same server, so the login cookie applies).
         */
        @JavascriptInterface
        fun openNativeViewer(json: String) = runOnUiThread {
            if (!BuildConfig.NATIVE_VIEWER) return@runOnUiThread
            try {
                val o = org.json.JSONObject(json)
                val home = Uri.parse(prefs.getString(KEY_SERVER, "") ?: "")
                fun sameServer(url: String): Boolean {
                    val t = Uri.parse(url)
                    return t.host == home.host && t.port == home.port
                }
                if (o.optString("kind") == "video") {
                    val url = o.getString("url")
                    if (sameServer(url) && SplatXrActivity.isHeadset()) openVideoInVr(url)
                    return@runOnUiThread
                }
                // photos: {items: [{url, pos, look, up, maxDist}], index} (or one {url, pos, ...})
                val arr = o.optJSONArray("items") ?: org.json.JSONArray().put(o)
                val items = (0 until arr.length()).map { k -> photoItem(arr.getJSONObject(k)) }.filter { sameServer(it.url) }
                if (items.isEmpty()) return@runOnUiThread
                val index = o.optInt("index", 0).coerceIn(0, items.size - 1)
                if (SplatXrActivity.isHeadset() && !o.optBoolean("flat", false)) {
                    openPhotosInVr(items, index)
                    return@runOnUiThread
                }
                launchingViewer = true
                startActivity(SplatViewerActivity.intent(this@MainActivity, items, index))
            } catch (e: Exception) {
                launchingViewer = false
                Toast.makeText(this@MainActivity, "Could not open the viewer: ${e.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun photoItem(o: org.json.JSONObject): SplatViewerActivity.Item {
        fun vec(k: String, def: FloatArray): FloatArray =
            o.optJSONArray(k)?.takeIf { it.length() == 3 }?.let { a -> FloatArray(3) { a.getDouble(it).toFloat() } } ?: def
        return SplatViewerActivity.Item(
            o.getString("url"),
            vec("pos", floatArrayOf(0f, 0f, -0.5f)),
            vec("look", floatArrayOf(0f, 0f, 2.5f)),
            vec("up", floatArrayOf(0f, -1f, 0f)),
            o.optDouble("maxDist", 0.0).toFloat(),
        )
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
            android.util.Log.w("splatter", "page load failed: ${request.url} ${error.errorCode} ${error.description}")
            val msg = "${request.url}\n\n${error.description}\n\nIs the server running and is this device on the same network (or Tailscale)?"
            // only while our window is showing (a dialog for a background activity crashes the app)
            if (isResumed) showLoadError(msg) else pendingLoadError = msg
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
