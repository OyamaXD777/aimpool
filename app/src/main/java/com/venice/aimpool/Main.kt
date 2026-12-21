package com.venice.aimpool

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.app.*
import android.content.Context
import android.content.Intent
import android.graphics.*
import android.hardware.display.DisplayManager
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.*
import android.provider.Settings
import android.view.*
import android.view.accessibility.AccessibilityEvent
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.NotificationCompat
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.*

// ---------- CONFIG ----------
object Config {
    var lineThickness = 4f
    var lineOpacity = 180
    var aimLengthPx = 700f
    var showGhostBall = true
    var showTargetLine = true
    var showPowerBar = true
    var autoPlay = false
    var autoQueue = false
    var cornerTL = PointF(0f, 0f)
    var cornerBR = PointF(0f, 0f)
    var calibrated = false

    fun pockets(): List<PointF> {
        val l = cornerTL.x; val t = cornerTL.y
        val r = cornerBR.x; val b = cornerBR.y
        val mx = (l + r) / 2f
        return listOf(PointF(l, t), PointF(mx, t), PointF(r, t),
                      PointF(l, b), PointF(mx, b), PointF(r, b))
    }

    fun ballRadius() = ((cornerBR.x - cornerTL.x) / 48f).coerceAtLeast(8f)

    fun save(c: Context) {
        c.getSharedPreferences("cfg", 0).edit().apply {
            putFloat("th", lineThickness); putInt("op", lineOpacity)
            putFloat("len", aimLengthPx); putBoolean("gh", showGhostBall)
            putBoolean("tl", showTargetLine); putBoolean("pb", showPowerBar)
            putBoolean("ap", autoPlay); putBoolean("aq", autoQueue)
            putFloat("ctl", cornerTL.x); putFloat("ctt", cornerTL.y)
            putFloat("cbr", cornerBR.x); putFloat("cbb", cornerBR.y)
            putBoolean("cal", calibrated)
        }.apply()
    }

    fun load(c: Context) {
        val p = c.getSharedPreferences("cfg", 0)
        lineThickness = p.getFloat("th", 4f)
        lineOpacity = p.getInt("op", 180)
        aimLengthPx = p.getFloat("len", 700f)
        showGhostBall = p.getBoolean("gh", true)
        showTargetLine = p.getBoolean("tl", true)
        showPowerBar = p.getBoolean("pb", true)
        autoPlay = p.getBoolean("ap", false)
        autoQueue = p.getBoolean("aq", false)
        cornerTL = PointF(p.getFloat("ctl", 0f), p.getFloat("ctt", 0f))
        cornerBR = PointF(p.getFloat("cbr", 0f), p.getFloat("cbb", 0f))
        calibrated = p.getBoolean("cal", false)
    }
}

// ---------- SOLVER ----------
data class Ball(val c: PointF, val isCue: Boolean)

object AimSolver {
    data class Sol(val cue: PointF, val ghost: PointF, val target: PointF,
                   val pocket: PointF, val power: Float)

    fun solve(cue: PointF, balls: List<Ball>, pockets: List<PointF>, r: Float): Sol? {
        val others = balls.filter { !it.isCue }
        var best: Sol? = null
        var bestScore = -1e9f
        for (b in others) for (p in pockets) {
            val dxP = p.x - b.c.x; val dyP = p.y - b.c.y
            val dP = hypot(dxP, dyP); if (dP < r) continue
            val pdx = dxP / dP; val pdy = dyP / dP
            val gx = b.c.x - pdx * r * 2f; val gy = b.c.y - pdy * r * 2f
            val dxG = gx - cue.x; val dyG = gy - cue.y
            val dG = hypot(dxG, dyG); if (dG < r) continue
            val adx = dxG / dG; val ady = dyG / dG
            val cosA = (adx * pdx + ady * pdy).coerceIn(-1f, 1f)
            val cut = Math.toDegrees(acos(cosA.toDouble())).toFloat()
            if (cut > 82f) continue
            if (blocked(cue, PointF(gx, gy), others, b, r)) continue
            if (blocked(b.c, p, others, b, r)) continue
            val score = (82f - cut) * 2f - dG * 0.02f - dP * 0.03f
            if (score > bestScore) {
                bestScore = score
                best = Sol(cue, PointF(gx, gy), b.c, p,
                    ((dG + dP) / 1400f).coerceIn(0.15f, 1f))
            }
        }
        return best
    }

    private fun blocked(a: PointF, b: PointF, balls: List<Ball>, ig: Ball, r: Float): Boolean {
        for (o in balls) {
            if (o === ig) continue
            if (segDist(o.c, a, b) < r * 1.8f) return true
        }
        return false
    }

    private fun segDist(p: PointF, a: PointF, b: PointF): Float {
        val dx = b.x - a.x; val dy = b.y - a.y
        val l2 = dx * dx + dy * dy
        if (l2 == 0f) return hypot(p.x - a.x, p.y - a.y)
        val t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / l2).coerceIn(0f, 1f)
        return hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy))
    }
}

// ---------- DETEKSI BOLA ----------
object Detector {
    fun detect(bmp: Bitmap, roi: Rect, r: Float): Pair<PointF?, List<Ball>> {
        val m = Mat(); Utils.bitmapToMat(bmp, m)
        val gray = Mat(); Imgproc.cvtColor(m, gray, Imgproc.COLOR_RGBA2GRAY)
        val hsv = Mat(); Imgproc.cvtColor(m, hsv, Imgproc.COLOR_RGBA2RGB)
        Imgproc.cvtColor(hsv, hsv, Imgproc.COLOR_RGB2HSV)
        val cir = Mat()
        Imgproc.HoughCircles(gray, cir, Imgproc.HOUGH_GRADIENT, 1.0, r * 2.2,
            90.0, 26.0, (r * 0.75f).toInt(), (r * 1.35f).toInt())
        val balls = mutableListOf<Ball>()
        var cue: PointF? = null
        var bestCue = 0.0
        for (i in 0 until cir.cols()) {
            val d = cir.get(0, i) ?: continue
            val x = d[0].toFloat(); val y = d[1].toFloat()
            if (!roi.contains(org.opencv.core.Point(x.toDouble(), y.toDouble()))) continue
            val sub = Mat(hsv, Rect((x - r).toInt(), (y - r).toInt(),
                (r * 2).toInt(), (r * 2).toInt()))
            val mean = Core.mean(sub)
            val s = mean.`val`[1]; val v = mean.`val`[2]
            val roiCenterY = (roi.tl().y + roi.br().y) / 2.0
            if (s < 55 && v > 170 && y > roiCenterY) {
                val sc = v - s
                if (sc > bestCue) { bestCue = sc; cue = PointF(x, y) }
            } else balls.add(Ball(PointF(x, y), false))
        }
        return cue to balls
    }
}

// ---------- OVERLAY VIEW ----------
class OverlayView(c: Context) : View(c) {
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val txt = Paint().apply { color = Color.WHITE; textSize = 46f }

    var sol: AimSolver.Sol? = null
        set(v) { field = v; postInvalidateOnAnimation() }

    var calibrating = false
    private var tmpTL: PointF? = null

    override fun onDraw(canvas: Canvas) {
        if (calibrating) {
            fill.color = Color.argb(60, 255, 60, 60)
            canvas.drawRect(0f, 0f, width.toFloat(), height.toFloat(), fill)
            tmpTL?.let {
                line.color = Color.RED; line.strokeWidth = 6f
                canvas.drawCircle(it.x, it.y, 40f, line)
            }
            canvas.drawText("Tap pojok KIRI-ATAS meja", 60f, 160f, txt)
            if (tmpTL != null) canvas.drawText("Tap pojok KANAN-BAWAH meja", 60f, 230f, txt)
            return
        }

        val s = sol ?: return
        val a = Config.lineOpacity
        if (Config.showTargetLine) {
            line.color = Color.argb(a / 2, 255, 210, 60)
            line.strokeWidth = Config.lineThickness * 0.7f
            canvas.drawLine(s.target.x, s.target.y, s.pocket.x, s.pocket.y, line)
        }
        val dx = s.ghost.x - s.cue.x; val dy = s.ghost.y - s.cue.y
        val d = hypot(dx, dy).coerceAtLeast(1f)
        val ex = s.cue.x + dx / d * (d + Config.aimLengthPx)
        val ey = s.cue.y + dy / d * (d + Config.aimLengthPx)
        line.color = Color.argb(a, 60, 255, 120)
        line.strokeWidth = Config.lineThickness
        canvas.drawLine(s.cue.x, s.cue.y, ex, ey, line)

        if (Config.showGhostBall) {
            fill.color = Color.argb(a / 3, 60, 255, 120)
            canvas.drawCircle(s.ghost.x, s.ghost.y, Config.ballRadius(), fill)
            line.color = Color.argb(a, 60, 255, 120); line.strokeWidth = 2f
            canvas.drawCircle(s.ghost.x, s.ghost.y, Config.ballRadius(), line)
        }
        if (Config.showPowerBar) {
            val h = 220f; val top = s.cue.y - h / 2f
            fill.color = Color.argb(a / 4, 0, 0, 0)
            canvas.drawRect(s.cue.x - 90f, top, s.cue.x - 74f, top + h, fill)
            fill.color = Color.argb(a, 255, 90, 60)
            canvas.drawRect(s.cue.x - 90f, top + h * (1 - s.power), s.cue.x - 74f, top + h, fill)
        }
    }

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (!calibrating || e.action != MotionEvent.ACTION_UP) return true
        if (tmpTL == null) {
            tmpTL = PointF(e.x, e.y); invalidate()
        } else {
            Config.cornerTL = tmpTL!!
            Config.cornerBR = PointF(e.x, e.y)
            Config.calibrated = true
            Config.save(context)
            tmpTL = null; calibrating = false
            invalidate()
            OverlayService.instance?.setCalibrating(false)
        }
        return true
    }
}

// ---------- CAPTURE ----------
class Capture(
    private val p: MediaProjection,
    private val w: Int,
    private val h: Int,
    val onFrame: (Bitmap) -> Unit
) {
    private val reader = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 2)
    private var vd: android.hardware.display.VirtualDisplay? = null
    private val hd = Handler(Looper.getMainLooper())

    fun start() {
        val cw = w
        val ch = h
        vd = p.createVirtualDisplay(
            "cap", cw, ch, 320,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, reader.surface, null, hd
        )
        reader.setOnImageAvailableListener({ r ->
            val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            try {
                val pl = img.planes[0]
                val rw = pl.rowStride / pl.pixelStride
                val b = Bitmap.createBitmap(rw, ch, Bitmap.Config.ARGB_8888)
                b.copyPixelsFromBuffer(pl.buffer)
                onFrame(Bitmap.createBitmap(b, 0, 0, cw, ch))
                b.recycle()
            } catch (_: Exception) {
            } finally {
                img.close()
            }
        }, hd)
    }

    fun stop() {
        vd?.release()
        reader.close()
    }
}

// ---------- OVERLAY SERVICE ----------
class OverlayService : Service() {
    companion object { var instance: OverlayService? = null }

    private var wm: WindowManager? = null
    private var view: OverlayView? = null
    private var cap: Capture? = null
    private var proj: MediaProjection? = null
    private var busy = false
    private var lastShot = 0L
    private var lp: WindowManager.LayoutParams? = null

    override fun onBind(i: Intent?) = null

    override fun onCreate() {
        super.onCreate(); instance = this
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(
                NotificationChannel("aim", "AimPool", NotificationManager.IMPORTANCE_LOW))
    }

    override fun onStartCommand(i: Intent?, f: Int, s: Int): Int {
        startForeground(1, NotificationCompat.Builder(this, "aim")
            .setContentTitle("AimPool aktif")
            .setSmallIcon(android.R.drawable.ic_menu_mylocation)
            .build())
        if (i?.action == "START" && proj == null) {
            val code = i.getIntExtra("code", -1)
            val data = i.getParcelableExtra<Intent>("data") ?: return START_STICKY
            proj = getSystemService(MediaProjectionManager::class.java).getMediaProjection(code, data)
            val dm = resources.displayMetrics
            val sw = dm.widthPixels; val sh = dm.heightPixels
            val sc = 720f / sw
            cap = Capture(proj!!, 720, (sh * sc).toInt()) { b -> process(b, sc) }
            cap!!.start(); addOverlay()
        }
        if (i?.action == "STOP") stopSelf()
        return START_STICKY
    }

    private fun process(bmp: Bitmap, sc: Float) {
        if (busy || !Config.calibrated || view?.calibrating == true) { bmp.recycle(); return }
        busy = true
        try {
            val r = Config.ballRadius() * sc
            val roi = Rect((Config.cornerTL.x * sc).toInt(), (Config.cornerTL.y * sc).toInt(),
                (Config.cornerBR.x * sc).toInt(), (Config.cornerBR.y * sc).toInt())
            val (cue, balls) = Detector.detect(bmp, roi, r)
            if (cue == null) { view?.sol = null; return }
            val cueS = PointF(cue.x / sc, cue.y / sc)
            val ballsS = balls.map { Ball(PointF(it.c.x / sc, it.c.y / sc), false) }
            val s = AimSolver.solve(cueS, ballsS, Config.pockets(), Config.ballRadius())
            view?.sol = s
            if (s != null && Config.autoPlay &&
                SystemClock.elapsedRealtime() - lastShot > 1200) {
                lastShot = SystemClock.elapsedRealtime()
                AutoPlayService.inst?.shoot(s.cue, s.ghost, s.power)
            }
        } finally { busy = false; bmp.recycle() }
    }

    private fun addOverlay() {
        wm = getSystemService(WindowManager::class.java)
        val v = OverlayView(this)
        lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_SECURE,
            PixelFormat.TRANSLUCENT)
        wm!!.addView(v, lp); view = v
    }

    fun setCalibrating(on: Boolean) {
        val v = view ?: return
        val p = lp ?: return
        v.calibrating = on
        p.flags = if (on)
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_SECURE
        else
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or WindowManager.LayoutParams.FLAG_SECURE
        wm?.updateViewLayout(v, p); v.invalidate()
    }

    override fun onDestroy() {
        cap?.stop(); proj?.stop(); view?.let { wm?.removeView(it) }; instance = null
        super.onDestroy()
    }
}

// ---------- AUTOPLAY ----------
class AutoPlayService : AccessibilityService() {
    companion object { var inst: AutoPlayService? = null }
    override fun onServiceConnected() { inst = this }
    override fun onAccessibilityEvent(e: AccessibilityEvent?) {}
    override fun onInterrupt() {}

    fun shoot(cue: PointF, ghost: PointF, power: Float) {
        val dx = ghost.x - cue.x; val dy = ghost.y - cue.y
        val d = hypot(dx, dy).coerceAtLeast(1f)
        val len = d + 600f * power + 200f
        val p = Path().apply {
            moveTo(cue.x, cue.y); lineTo(cue.x + dx / d * len, cue.y + dy / d * len)
        }
        dispatchGesture(GestureDescription.Builder()
            .addStroke(GestureDescription.StrokeDescription(p, 0, (140 + 420 * power).toLong()))
            .build(), null, null)
        if (Config.autoQueue) Handler(Looper.getMainLooper()).postDelayed({
            val dm = resources.displayMetrics
            val x = dm.widthPixels * 0.5f; val y = dm.heightPixels * 0.86f
            val q = Path().apply { moveTo(x, y); lineTo(x + 1f, y) }
            dispatchGesture(GestureDescription.Builder()
                .addStroke(GestureDescription.StrokeDescription(q, 0, 60)).build(), null, null)
        }, 2500)
    }
}

// ---------- MAIN ----------
class MainActivity : AppCompatActivity() {
    override fun onCreate(b: Bundle?) {
        super.onCreate(b)
        Config.load(this)
        OpenCVLoader.initLocal()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(40, 80, 40, 40)
        }
        fun btn(t: String, f: () -> Unit) {
            root.addView(Button(this).apply { text = t; setOnClickListener { f() } })
        }
        fun slider(t: String, min: Float, max: Float, cur: Float, f: (Float) -> Unit) {
            root.addView(TextView(this).apply { text = t })
            root.addView(SeekBar(this).apply {
                this.max = (max - min).toInt(); progress = (cur - min).toInt()
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(s: SeekBar?, p: Int, u: Boolean) = f(min + p)
                    override fun onStartTrackingTouch(s: SeekBar?) {}
                    override fun onStopTrackingTouch(s: SeekBar?) {}
                })
            })
        }
        fun sw(t: String, cur: Boolean, f: (Boolean) -> Unit) {
            root.addView(Switch(this).apply {
                text = t; isChecked = cur
                setOnCheckedChangeListener { _, v -> f(v) }
            })
        }

        btn("1. Izin Overlay") {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")))
        }
        btn("2. Izin Accessibility") { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        btn("3. Mulai Overlay") {
            startActivityForResult(
                getSystemService(MediaProjectionManager::class.java).createScreenCaptureIntent(), 11)
        }
        btn("Kalibrasi Meja") { OverlayService.instance?.setCalibrating(true) }
        btn("Stop") { startService(Intent(this, OverlayService::class.java).setAction("STOP")) }

        slider("Tebal garis", 1f, 20f, Config.lineThickness) {
            Config.lineThickness = it; Config.save(this)
        }
        slider("Opacity garis", 20f, 255f, Config.lineOpacity.toFloat()) {
            Config.lineOpacity = it.toInt(); Config.save(this)
        }
        slider("Panjang garis bantu", 200f, 2000f, Config.aimLengthPx) {
            Config.aimLengthPx = it; Config.save(this)
        }
        sw("Autoplay", Config.autoPlay) { Config.autoPlay = it; Config.save(this) }
        sw("Auto queue", Config.autoQueue) { Config.autoQueue = it; Config.save(this) }

        setContentView(ScrollView(this).apply { addView(root) })
    }

    override fun onActivityResult(req: Int, res: Int, data: Intent?) {
        super.onActivityResult(req, res, data)
        if (req == 11 && res == RESULT_OK && data != null) {
            startForegroundService(Intent(this, OverlayService::class.java)
                .setAction("START").putExtra("code", res).putExtra("data", data))
        }
    }
}
