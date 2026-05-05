# Using Your Phone as an IP Camera for YOLO Detection

**No webcam? No Pi Camera? No problem.** Any Android or iPhone on the same Wi-Fi network can stream live video to your Raspberry Pi or Ubuntu machine for real-time YOLO detection.

---

## How It Works

Your phone runs a free app that broadcasts its camera as a video stream over your local Wi-Fi. Your Pi connects to that stream using an RTSP URL — the same way security cameras work — and feeds the frames into YOLO for detection.

This chapter uses **RTSP** (Real Time Streaming Protocol) exclusively. It is the most reliable protocol for this use case — lower latency than HTTP/MJPEG, far fewer corrupted frames over Wi-Fi, and it works on both Android and iPhone.

---

## Prerequisites

This chapter assumes you have already completed the main tutorial and have:

- YOLO11n exported to NCNN format (`yolo11n_ncnn_model` folder)
- Virtual environment set up with `ultralytics` installed
- Display working on X11/Xorg (not Wayland)

> **Ubuntu display note:** `cv2.imshow` does not work on Wayland (Ubuntu's default). You must switch to Xorg. At the login screen click your username, then click the **gear icon** bottom-right and select **"Ubuntu on Xorg"**. To make this permanent:
> ```bash
> sudo nano /etc/gdm3/custom.conf
> # Uncomment this line:   WaylandEnable=false
> sudo systemctl restart gdm3
> ```
> Then log out and back in. Verify with `echo $XDG_SESSION_TYPE` — it must say `x11`.

> **OpenCV note:** Use the system OpenCV installed via `apt`, not pip. The pip version has Qt/Wayland conflicts that cause black windows.
> ```bash
> pip uninstall opencv-python opencv-python-headless -y
> sudo apt install -y python3-opencv
> ```

---

## Part 1 — Android: IP Webcam App

**IP Webcam** by Pavel Khlebovich is the recommended app. It is free, reliable, and exposes a standard RTSP H.264 stream that OpenCV reads directly.

### Install

Search **"IP Webcam"** on Google Play, or use this link:
`https://play.google.com/store/apps/details?id=com.pas.webcam`

### Phone Settings (configure before starting the server)

Getting these settings right is the single biggest factor for smooth detection on a Pi 4. Open the app, go to **Settings** before tapping Start server, and set:

| Setting | Recommended value | Why |
|---|---|---|
| Video resolution | **320×240** | Less data over Wi-Fi, fewer decode errors, faster inference |
| Quality | **45%** | Reduces H.264 bitrate without visible quality loss at this resolution |
| FPS limit | **15** | Pi 4 runs at 4–6 FPS inference — streaming faster wastes bandwidth |
| Orientation | Lock to your preference | Prevents mid-stream rotation glitches |

> These exact values were tested and confirmed working on Raspberry Pi 4 over a standard home Wi-Fi. Higher resolutions like 640×480 cause H.264 decode errors (`cabac decode`, `left block unavailable`) because the Pi's FFmpeg receives more compressed data than the Wi-Fi can deliver cleanly.

### Start the Server

1. Open IP Webcam
2. Configure settings as above
3. Scroll to the bottom and tap **"Start server"**
4. The app shows your stream URLs at the bottom of the screen:
   ```
   http://192.168.1.103:8080
   rtsp://192.168.1.103:8080/h264_pcm.sdp
   ```
5. Note your phone's IP address — you will need it in the script

Keep the app open and the screen on while running detection. The free version requires the screen to stay on; the paid version supports background mode.

### Which RTSP URL to use

IP Webcam exposes two RTSP streams:

| URL | When to use |
|---|---|
| `rtsp://IP:8080/h264_pcm.sdp` | **Try this first** — generally cleaner |
| `rtsp://IP:8080/h264_ulaw.sdp` | Fallback if `h264_pcm.sdp` gives errors |

Both carry the same H.264 video. The difference is only the audio codec, which we ignore.

---

## Part 2 — iPhone / iOS

iPhone apps expose RTSP streams that work identically with the script below. Recommended free options:

| App | RTSP URL format | Notes |
|---|---|---|
| **OctoStream – RTSP Server** | `rtsp://IP:8554/live` | Shows URL on screen, simplest setup |
| **Periscope HD** | `rtsp://IP:8554/live` | Reliable H.264, free |
| **IP4K** | shown in app | URL displayed prominently |

All three work the same way: install the app, tap Start, copy the RTSP URL shown on screen, paste into the script.

> **iOS important:** Keep the app in the foreground at all times. iOS suspends background network servers and will disconnect the stream within seconds of backgrounding the app.

---

## Part 3 — Same Wi-Fi Check

Both the phone and the Pi must be on **the same Wi-Fi network** (same router). This is the most common reason connections fail.

Check the Pi's IP:
```bash
hostname -I
```

Check the phone's IP from the IP Webcam app. The first three numbers must match — for example both on `192.168.1.x`. If the phone is on mobile data or a guest network, the stream will not be reachable from the Pi.

---

## Part 4 — Test the Stream Before Running YOLO

Always confirm the RTSP stream is reachable from the Pi before loading the heavy YOLO model:

```bash
sudo apt install -y ffmpeg

# Grab one frame — should produce a non-empty JPEG
ffmpeg -rtsp_transport tcp \
       -i rtsp://192.168.1.103:8080/h264_pcm.sdp \
       -frames:v 1 test_frame.jpg -y 2>/dev/null

ls -lh test_frame.jpg   # non-zero file size = stream is working
```

If the file is empty or the command hangs for more than 10 seconds, the stream is not reachable. Check the Wi-Fi connection and confirm the app server is still running.

---

## Part 5 — Live Detection Script

Save this as `ipcam_detect.py` in your project folder. **Edit the two lines at the top** to match your phone's IP and your model path.

```python
import cv2
from ultralytics import YOLO
import threading
import time
import os

# ── Edit these two lines ──────────────────────────────────────────────
RTSP_URL = "rtsp://192.168.1.103:8080/h264_pcm.sdp"  # your phone's IP
MODEL    = "/home/urrt/testYolo/yolo11n_ncnn_model"   # your model path
W, H     = 640, 480                                    # display window size
CONF     = 0.25                                        # detection confidence
# ─────────────────────────────────────────────────────────────────────

model   = YOLO(MODEL, task="detect")
lock    = threading.Lock()
running = True
ipFrame = None


def frameGrabber(url):
    """
    Runs in a background thread — grabs RTSP frames continuously.

    This threading approach is critical. Without it, cap.read() blocks the
    main thread waiting for network frames, so cv2.waitKey() never fires
    and the window stays black and frozen.
    """
    global ipFrame, running
    # TCP is more reliable than UDP over Wi-Fi — reduces corrupted frames
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|buffer_size;65536"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # tiny buffer = always the latest frame
    cap.set(cv2.CAP_PROP_FPS, 15)        # request 15fps from stream
    if not cap.isOpened():
        print("[ERROR] Cannot open RTSP stream.")
        print("        → Is IP Webcam running on the phone?")
        print("        → Are phone and Pi on the same Wi-Fi?")
        print("        → Try h264_ulaw.sdp if h264_pcm.sdp does not connect")
        running = False
        return
    print("[INFO] Stream connected.")
    while running:
        ret, frame = cap.read()
        if ret:
            with lock:
                ipFrame = frame.copy()
        else:
            time.sleep(0.01)  # brief pause on bad frame — avoid spinning
    cap.release()
    print("[INFO] Stream thread stopped.")


# Start the background frame grabber thread
thread = threading.Thread(target=frameGrabber, args=(RTSP_URL,), daemon=True)
thread.start()

print("[INFO] Connecting to stream, please wait...")
time.sleep(3)  # give the thread time to connect and fill the first frame

if not running or ipFrame is None:
    print("[ERROR] No frames received. Check RTSP URL and Wi-Fi connection.")
    running = False
    exit(1)

print("[INFO] Detection started. Press Q to quit, S to save screenshot.")

fps        = 0
annotated  = None
prev_frame = None

while True:
    # Get the latest frame from the background thread
    with lock:
        if ipFrame is None:
            time.sleep(0.01)
            continue
        frame = ipFrame.copy()

    # Skip stale frames — if the thread has not grabbed a new one yet,
    # redisplay the last annotated result without re-running inference.
    if prev_frame is not None and cv2.norm(frame, prev_frame) < 1.0:
        if annotated is not None:
            cv2.imshow("YOLO IP Camera", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue
    prev_frame = frame.copy()

    # Resize to display size for inference
    frame = cv2.resize(frame, (W, H))

    # Run YOLO inference — measure actual inference time for FPS display
    t0      = time.time()
    results = model(frame, conf=CONF, verbose=False)[0]
    inf_ms  = (time.time() - t0) * 1000

    # Smooth FPS with exponential moving average
    fps = fps * 0.8 + 0.2 * (1000.0 / max(inf_ms, 1.0))

    # Draw bounding boxes on the frame
    annotated = results.plot()

    # Overlay stats
    n_det = len(results.boxes)
    cv2.putText(annotated, f"FPS: {fps:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(annotated, f"Objects: {n_det}",
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated, f"Inf: {inf_ms:.0f}ms",
                (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("YOLO IP Camera", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        fname = f"capture_{int(time.time())}.jpg"
        cv2.imwrite(fname, annotated)
        print(f"[INFO] Screenshot saved: {fname}")

# Clean shutdown
running = False
thread.join(timeout=3)
cv2.destroyAllWindows()
import gc; gc.collect()
import os; os._exit(0)
```

---

## Part 6 — Running the Script

```bash
cd ~/testYolo
source env/bin/activate
python ipcam_detect.py
```

The window opens within a few seconds of the stream connecting. Press `q` to quit, `s` to save a screenshot with bounding boxes drawn.

---

## Part 7 — Still Image from Phone Camera

To grab a single frame from the phone and run detection on it without opening a live window:

```bash
# Step 1: grab one frame from the stream
ffmpeg -rtsp_transport tcp \
       -i rtsp://192.168.1.103:8080/h264_pcm.sdp \
       -frames:v 1 phone_snap.jpg -y

# Step 2: run still-image detection
python image_detect.py --model yolo11n_ncnn_model --image phone_snap.jpg
```

---

## Part 8 — Expected Performance on Pi 4

The Pi 4's CPU is the hard ceiling for speed. YOLO inference cannot go faster without hardware acceleration.

| Phone resolution | Expected Pi 4 FPS |
|---|---|
| 320×240 (recommended) | **4–6 FPS** |
| 640×480 | 2–3 FPS |
| 1280×720 | under 1 FPS |

**320×240 at 15 FPS from the phone is the confirmed working sweet spot for Pi 4.** The Pi runs inference at 4–6 FPS which is the real bottleneck. Streaming at a higher resolution than that only wastes Wi-Fi bandwidth and introduces H.264 decode errors.

---

## Troubleshooting

**"Cannot open RTSP stream"**
- Confirm phone and Pi are on the same Wi-Fi router — not one on mobile data
- The phone's IP address changes each time you reconnect to Wi-Fi — check the app for the current IP
- Try the alternative URL: swap `h264_pcm.sdp` for `h264_ulaw.sdp`
- Run the ffmpeg test from Part 4 to confirm the stream is reachable before loading the model

**Pixelated or corrupted frames (cabac/qscale errors in the terminal)**
- Set phone resolution to 320×240 in IP Webcam settings
- Set quality to 45% in IP Webcam settings
- Move the phone physically closer to the Wi-Fi router
- These errors are caused by Wi-Fi dropping partial H.264 packets — lower bitrate fixes it

**Black window / no display**
- You are running on Wayland. Switch to Xorg at the login screen (gear icon → Ubuntu on Xorg)
- Confirm with `echo $XDG_SESSION_TYPE` — must say `x11`

**FPS shows extremely high values (5000+)**
- The stale frame detection (`cv2.norm` check) is preventing this in the script above
- If you see it, make sure you are using the script from Part 5 exactly as written

**Detection works but is slow**
- 4–6 FPS is normal and expected on Pi 4 with YOLO11n NCNN — this is the hardware limit
- Confirm you are loading the `_ncnn_model` folder, not the `.pt` file
- Keep phone resolution at 320×240

**iPhone stream disconnects after a few minutes**
- iOS kills background network services — keep the app in the foreground
- Disable auto-lock (Settings → Display & Brightness → Auto-Lock → Never) while running

---

## Quick Reference

```bash
# Activate environment
cd ~/testYolo && source env/bin/activate

# Run live detection
python ipcam_detect.py

# Test stream reachability first
ffmpeg -rtsp_transport tcp \
       -i rtsp://192.168.1.103:8080/h264_pcm.sdp \
       -frames:v 1 test.jpg -y && ls -lh test.jpg

# Grab a still and run detection on it
ffmpeg -rtsp_transport tcp \
       -i rtsp://192.168.1.103:8080/h264_pcm.sdp \
       -frames:v 1 snap.jpg -y
python image_detect.py --model yolo11n_ncnn_model --image snap.jpg
```

**IP Webcam settings confirmed working on Raspberry Pi 4:**

| Setting | Value |
|---|---|
| Video resolution | 320×240 |
| Quality | 45% |
| FPS limit | 15 |
| RTSP URL to use | `rtsp://PHONE_IP:8080/h264_pcm.sdp` |
| Fallback RTSP URL | `rtsp://PHONE_IP:8080/h264_ulaw.sdp` |

---

*This chapter is part of the YOLO on Raspberry Pi 4/5 and Ubuntu tutorial series. The detection script requires the NCNN model and virtual environment from the main tutorial.*
