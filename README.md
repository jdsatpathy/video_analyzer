# 📷 Video Analyzer — Smart Intruder Detection System

A real-time AI-powered security camera that watches your camera feed, detects intruders (people, dogs, cats, birds, etc.), sounds an alarm, saves snapshot evidence, and sends alerts straight to your phone via Telegram.

---

## 🧠 How It Works (For Dummies)

Think of this like a security guard that:
1. **Watches** your webcam 24/7
2. **Detects** if anything interesting (like a person or animal) appears
3. **Sounds the alarm** — both a sound alert and a text-to-speech announcement
4. **Saves a photo** of the intruder as evidence
5. **Texts you a photo** on Telegram

---

## 🏗️ Architecture Diagram

```mermaid
flowchart TD
    CAM["📷 Webcam\n(1080p)"] --> FRAME["Frame Loop\n~10 fps"]

    FRAME --> MOTION["🔍 Motion Detector\n(Frame Diff)"]
    FRAME --> BUFFER["🗂️ Frame Buffer\n(rolling 5s)"]
    FRAME --> RECORDER["🎬 Video Recorder\n(event_*.mp4)"]
    FRAME --> DISPLAY["🖥️ Live Display Window\n(Bounding Boxes + Clock)"]

    MOTION -- "Motion detected?" --> YOLO

    subgraph BG ["⚙️ Background Thread (non-blocking)"]
        YOLO["🤖 YOLO Model\nObject Detection"]
        YOLO --> INTRUDER{"Intruder\nin list?"}
        INTRUDER -- "Yes" --> ALARM["🔊 Alarm\nafplay + say"]
        INTRUDER -- "Yes" --> SNAP["📸 Save Snapshot\nsnapshots/intruder_*.jpg\n(10s cooldown)"]
        INTRUDER -- "Yes" --> BESTVIEW["🔬 Best View Worker\n(samples buffer,\npicks highest confidence)"]
        INTRUDER -- "No" --> CLEAR["✅ Clear Alert Flag"]
    end

    BESTVIEW --> TELEGRAM["📱 Telegram Alert\n(photo + caption)\n(60s cooldown)"]
    SNAP -.-> SNAPDIR["📁 snapshots/"]
    RECORDER -.-> RECDIR["📁 recordings/"]

    style BG fill:#1e293b,stroke:#334155,color:#f1f5f9
    style INTRUDER fill:#7f1d1d,stroke:#b91c1c,color:#fef2f2
    style TELEGRAM fill:#1e3a5f,stroke:#2563eb,color:#eff6ff
    style SNAP fill:#14532d,stroke:#16a34a,color:#f0fdf4
    style BESTVIEW fill:#3b0764,stroke:#7c3aed,color:#faf5ff
```

---

## ⚡ Quick Start

### 1. Install dependencies

```bash
pip install -r requirement.txt
```

### 2. Configure `config.hocon`

```hocon
model_name    = "yolov5su.pt"          # AI model file
intruder_list = ["person", "dog", "cat", "bird"]   # what triggers an alarm
video_quality = "medium"               # low / medium / high

# Optional — fill in to get Telegram photo alerts
telegram_token   = "YOUR_BOT_TOKEN"
telegram_chat_id = "YOUR_CHAT_ID"
```

### 3. Run

```bash
python main.py
```

Press **`q`** to quit.

---

## 📁 Project Structure

```
video_analyzer/
├── main.py            # All application logic
├── config.hocon       # Your settings (edit this!)
├── requirement.txt    # Python dependencies
├── yolov5su.pt        # AI model weights (auto-downloaded on first run)
├── alert_sound.mp3    # Short alarm sound
├── alert_sound_long.mp3
├── snapshots/         # 📸 Intruder photos saved here
└── recordings/        # 🎬 Event video clips saved here
```

---

## 🔔 Snapshot & Alert Behaviour

| Event | Action | Cooldown |
|---|---|---|
| Intruder detected | Alarm sound + voice alert | **5 seconds** |
| Intruder detected | Snapshot saved to `snapshots/` | **10 seconds** |
| Intruder detected | Best-view frame sent to Telegram | **60 seconds** |
| Motion without intruder | Nothing saved | — |

> Only intruder frames are ever saved to disk — no storage bloat from normal footage.

---

## 🤖 AI Model Details

| Model | Speed | Accuracy | Use When |
|---|---|---|---|
| `yolov5s.pt` | Fast | Good | Default — low-powered machines |
| `yolov5su.pt` | Fast+ | Better | **Recommended** — better accuracy |
| `yolov5m.pt` | Medium | Great | Faster GPUs |

The model runs on **every motion-changed frame**, not every frame — this saves significant CPU/GPU.

---

## 🎯 All Detectable Objects (COCO Classes)

The YOLOv5 model is trained on the **COCO dataset** and can detect **80 object classes**. Any of these can be added to `intruder_list` in `config.hocon`.

> 📖 Official source: [Ultralytics COCO Dataset Docs](https://docs.ultralytics.com/datasets/detect/coco/)

### 👥 People
`person`

### 🚗 Vehicles
`bicycle` · `car` · `motorcycle` · `airplane` · `bus` · `train` · `truck` · `boat`

### 🚦 Outdoor / Street
`traffic light` · `fire hydrant` · `stop sign` · `parking meter` · `bench`

### 🐦 Animals
`bird` · `cat` · `dog` · `horse` · `sheep` · `cow` · `elephant` · `bear` · `zebra` · `giraffe`

### 🎒 Accessories
`backpack` · `umbrella` · `handbag` · `tie` · `suitcase`

### ⚽ Sports & Recreation
`frisbee` · `skis` · `snowboard` · `sports ball` · `kite` · `baseball bat` · `baseball glove` · `skateboard` · `surfboard` · `tennis racket`

### 🍽️ Kitchen & Food
`bottle` · `wine glass` · `cup` · `fork` · `knife` · `spoon` · `bowl`
`banana` · `apple` · `sandwich` · `orange` · `broccoli` · `carrot` · `hot dog` · `pizza` · `donut` · `cake`

### 🛋️ Furniture & Indoor
`chair` · `couch` · `potted plant` · `bed` · `dining table` · `toilet`

### 💻 Electronics
`tv` · `laptop` · `mouse` · `remote` · `keyboard` · `cell phone`

### 🏠 Appliances
`microwave` · `oven` · `toaster` · `sink` · `refrigerator`

### 📚 Miscellaneous
`book` · `clock` · `vase` · `scissors` · `teddy bear` · `hair drier` · `toothbrush`

> **Example** — to alert on any vehicle entering your driveway:
> ```hocon
> intruder_list = ["car", "motorcycle", "truck", "bicycle"]
> ```

---

## 📱 Setting Up Telegram Alerts (Optional)

1. Message **@BotFather** on Telegram → `/newbot` → copy your **token**
2. Message **@userinfobot** → copy your **chat ID**
3. Paste both into `config.hocon`

That's it. When a best-view intruder shot is captured, it will appear in your Telegram chat within seconds.

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `Error: Could not open camera` | Check your webcam is connected and not used by another app |
| No alarm sound | Requires macOS (`afplay`). Sound may not work on Linux/Windows |
| High memory usage (~700 MB) | Normal — YOLO model is loaded in RAM |
| Telegram alerts not arriving | Double check `telegram_token` and `telegram_chat_id` in config |
| `yolov5s.pt not found` | Run once — it will be auto-downloaded by Ultralytics |
