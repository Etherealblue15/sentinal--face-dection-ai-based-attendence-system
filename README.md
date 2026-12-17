# SentinelFace — AI Face Recognition Attendance System

A full-stack, web-based Face Recognition Attendance System built with **Python**, **Flask**, **OpenCV**, **dlib / `face_recognition`**, and **SQLite**, featuring a modern dark-mode SaaS dashboard powered by **Tailwind CSS** and vanilla JavaScript.

---

## Features

- **Live MJPEG Camera Feed (`/video_feed`)**: Real-time webcam streaming with `0.25x` frame downscaling on a dedicated recognition worker thread for high-FPS video playback.
- **Sleek Corner-Bracket Overlays**: Displays recognized names, confidence scores, employee/student IDs, cooldown timers, or `"Unknown"` alerts in red.
- **Smart Cooldown Logic**: Automatically logs attendance to SQLite when a registered face is recognized, enforcing a configurable cooldown (default **10 minutes / 600s**) to prevent duplicate entries.
- **Instant User Registration Portal (`/register`)**: Enroll people with Name, Employee/Student ID, and Department/Role using either a **live webcam snapshot** or an **uploaded photo**. Updates the `registered_faces/encodings.pkl` 128-d face vector cache immediately without restarting the server.
- **Attendance Dashboard & Directory (`/logs`)**:
  - Live KPI cards: **Total Registered Users**, **Present Today**, **Last Recognized**, and **System Status**.
  - Real-time toast notifications when attendance is logged.
  - Searchable, date-filterable attendance table and a Registered Directory tab with face thumbnails.
- **One-Click CSV Export (`/export_csv`)**: Downloads the currently filtered attendance logs as a `.csv` file.

---

## Project Structure

```text
face-attendance-web/
├── app.py                  # Flask application, REST API & MJPEG streaming routes
├── camera.py               # OpenCV capture loop, 0.25x face recognition & overlays
├── database.py             # SQLite schema initialization & thread-safe CRUD helpers
├── encodings_manager.py    # 128-d face encoding extraction & atomic .pkl caching
├── requirements.txt        # Pinned, compatible Python dependencies
├── README.md               # Setup, configuration & troubleshooting guide
├── registered_faces/       # Saved reference portraits & encodings.pkl cache
└── templates/
    └── index.html          # Single-page dark-mode SaaS dashboard UI
```

---

## System Prerequisites

The `face_recognition` library relies on **dlib**. Depending on your OS, you can either install a prebuilt wheel (`dlib-bin`, included in `requirements.txt`) or compile `dlib` from source.

### Windows
- **Fastest (Recommended):** `requirements.txt` uses `dlib-bin`, which ships precompiled wheels so you do **not** need CMake or Visual Studio C++ Build Tools.
- **If compiling `dlib` from source:**
  1. Install [CMake](https://cmake.org/download/) and add it to `PATH`.
  2. Install **Visual Studio Build Tools** with the **Desktop development with C++** workload.

### macOS
- Install Xcode Command Line Tools and CMake (if building `dlib` from source):
  ```bash
  xcode-select --install
  brew install cmake
  ```
- Grant **Camera** permission to your Terminal / IDE under **System Settings → Privacy & Security → Camera**.

### Linux (Ubuntu / Debian)
- Install build dependencies and OpenCV system libraries:
  ```bash
  sudo apt update
  sudo apt install -y build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev python3-dev
  ```

---

## Installation & Quick Start

1. **Navigate into the project directory:**
   ```bash
   cd face-attendance-web
   ```

2. **Create and activate a virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install Python dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Start the server:**
   ```bash
   python app.py
   ```

5. **Open the dashboard:**
   Visit **http://127.0.0.1:5000** in your browser.

---

## Configuration (Optional Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `FLASK_HOST` | `127.0.0.1` | Host interface to bind (`0.0.0.0` for LAN access) |
| `FLASK_PORT` | `5000` | Port for the web server |
| `CAMERA_INDEX` | `0` | OpenCV camera index (`0` = primary webcam, `1` = external USB cam) |
| `ATTENDANCE_COOLDOWN_SECONDS` | `600` | Minimum seconds between duplicate logs for the same user (10 min default) |
| `FACE_TOLERANCE` | `0.52` | Euclidean distance threshold for a match (lower = stricter, typical `0.45–0.60`) |
| `ATTENDANCE_DB_PATH` | `./attendance.db` | Custom path for the SQLite database file |

---

## API Routes

| Method & Path | Description |
| --- | --- |
| `GET /` | Serves the single-page web dashboard |
| `GET /video_feed` | Multipart MJPEG live camera stream with bounding boxes |
| `GET /api/snapshot` | Captures a raw JPEG frame from the live webcam for registration |
| `POST /register` | Registers a user (`name`, `user_id`, `department`, `photo` / `snapshot_base64`) and updates `encodings.pkl` |
| `GET /logs` | Returns filtered attendance logs (`?date=YYYY-MM-DD&q=query`), KPI stats, and camera status |
| `GET /export_csv` | Downloads filtered attendance records as a `.csv` file |
| `GET /api/users` | Lists all registered users |
| `DELETE /api/users/<user_id>` | Removes a user, their reference photo, and cached encoding |
| `POST /api/camera/control` | Controls camera feed (`{"action": "pause" \| "resume" \| "reconnect"}`) |
| `POST /api/settings` | Updates runtime `cooldown_seconds` or `tolerance` |
| `GET /api/health` | Health check endpoint |

---

## Troubleshooting

### 1. Camera shows "CAMERA OFFLINE / STANDBY" or black feed
- **Close other camera apps:** On Windows, only one application can access a webcam at a time. Close Zoom, Teams, Camera app, or browser tabs using the webcam, then click **Reconnect** in the dashboard.
- **Check permissions:**
  - Windows: **Settings → Privacy & security → Camera → Let desktop apps access your camera**.
  - macOS: **System Settings → Privacy & Security → Camera**.
  - Linux: Ensure your user is in the `video` group (`sudo usermod -aG video $USER`).
- **Wrong camera index:** If you have multiple cameras (e.g., IR camera + RGB webcam), try `CAMERA_INDEX=1 python app.py`.

### 2. `UserWarning: pkg_resources is deprecated` or missing `pkg_resources`
- `face_recognition_models` imports `pkg_resources` from `setuptools`. `requirements.txt` pins `setuptools<81` to keep `pkg_resources` available cleanly.

### 3. "No face detected in the provided photo" during registration
- Ensure the face is front-facing, well-lit, and not heavily occluded by sunglasses or extreme shadows.
- Upload a higher-resolution portrait with only **one person** visible in the frame.
