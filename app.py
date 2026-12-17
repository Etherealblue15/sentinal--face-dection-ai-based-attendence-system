import atexit
import base64
import csv
import io
import os
import warnings
from datetime import datetime

warnings.filterwarnings(
    "ignore",
    message=".*pkg_resources is deprecated.*",
    category=UserWarning,
)

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

import database
from camera import FaceAttendanceCamera
from encodings_manager import REGISTERED_FACES_DIR, EncodingsManager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# Initialize database, encoding cache, and camera controller
database.init_db()
encodings_manager = EncodingsManager()
encodings_manager.sync_with_users(database.get_all_users())

DEFAULT_COOLDOWN = int(os.environ.get("ATTENDANCE_COOLDOWN_SECONDS", "600"))
DEFAULT_CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
DEFAULT_TOLERANCE = float(os.environ.get("FACE_TOLERANCE", "0.52"))

camera = FaceAttendanceCamera(
    encodings_manager=encodings_manager,
    camera_index=DEFAULT_CAMERA_INDEX,
    cooldown_seconds=DEFAULT_COOLDOWN,
    tolerance=DEFAULT_TOLERANCE,
    scale_factor=0.25,
)

if os.environ.get("DISABLE_CAMERA_AUTOSTART", "0") != "1":
    camera.start()

atexit.register(camera.stop)


def _decode_base64_image(data_url: str) -> bytes:
    """Decode a base64 image string (with or without data URL prefix)."""
    raw = data_url.strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc


@app.route("/", methods=["GET"])
def index():
    """Render the single-page Face Recognition Attendance dashboard."""
    return render_template("index.html")


@app.route("/video_feed", methods=["GET"])
def video_feed():
    """Stream real-time annotated MJPEG video from the webcam."""
    if not camera._running:
        camera.start()
    return Response(
        camera.generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.route("/api/snapshot", methods=["GET"])
def api_snapshot():
    """Capture a single clean JPEG frame from the live webcam for registration."""
    frame_bytes = camera.get_latest_raw_frame_jpeg()
    if frame_bytes is None:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Live webcam is currently offline or initializing. Please upload a photo instead.",
                }
            ),
            503,
        )
    return Response(
        frame_bytes,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.route("/register", methods=["POST"])
def register_user():
    """
    Register a new person with Name, Employee/Student ID, Department/Role,
    and either an uploaded photo, base64 webcam snapshot, or live camera capture.
    Immediately updates the .pkl face encoding cache without restarting the server.
    """
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        name = str(payload.get("name", "")).strip()
        user_id = str(payload.get("user_id", "")).strip()
        department = str(payload.get("department", "")).strip()
        snapshot_b64 = payload.get("snapshot_base64", "")
        use_live = bool(payload.get("use_live_snapshot", False))
        uploaded_file = None
    else:
        name = str(request.form.get("name", "")).strip()
        user_id = str(request.form.get("user_id", "")).strip()
        department = str(request.form.get("department", "")).strip()
        snapshot_b64 = str(request.form.get("snapshot_base64", "")).strip()
        use_live = str(request.form.get("use_live_snapshot", "")).lower() in (
            "1",
            "true",
            "yes",
        )
        uploaded_file = request.files.get("photo") or request.files.get("image")

    if not name or not user_id or not department:
        return (
            jsonify(
                {
                    "success": False,
                    "error": "Name, Employee/Student ID, and Department/Role are all required.",
                }
            ),
            400,
        )

    if database.get_user_by_id(user_id):
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"ID '{user_id}' is already registered in the system.",
                }
            ),
            409,
        )

    image_bytes = None
    try:
        if uploaded_file and uploaded_file.filename:
            image_bytes = uploaded_file.read()
        elif snapshot_b64:
            image_bytes = _decode_base64_image(snapshot_b64)
        elif use_live:
            image_bytes = camera.get_latest_raw_frame_jpeg()
            if not image_bytes:
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "Could not capture a live webcam frame. Ensure the camera is active or upload a photo.",
                        }
                    ),
                    503,
                )
        else:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Please capture a webcam snapshot or upload a face photo.",
                    }
                ),
                400,
            )

        if not image_bytes:
            return jsonify({"success": False, "error": "Empty image data provided."}), 400

        face_meta = encodings_manager.register_face(
            user_id=user_id,
            name=name,
            department=department,
            image_bytes=image_bytes,
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422
    except Exception as exc:
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Failed to process face encoding: {exc}",
                }
            ),
            500,
        )

    try:
        user_record = database.add_user(
            user_id=user_id,
            name=name,
            department=department,
            image_path=face_meta["image_path"],
        )
    except ValueError as exc:
        encodings_manager.remove_face(user_id)
        return jsonify({"success": False, "error": str(exc)}), 409
    except Exception as exc:
        encodings_manager.remove_face(user_id)
        return jsonify({"success": False, "error": f"Database error: {exc}"}), 500

    return (
        jsonify(
            {
                "success": True,
                "message": f"{name} ({user_id}) registered and face cache updated.",
                "user": user_record,
                "total_cached_faces": encodings_manager.count(),
            }
        ),
        201,
    )


@app.route("/logs", methods=["GET"])
def get_logs():
    """Return filtered attendance logs, KPI summary stats, and live camera/event telemetry."""
    date_filter = request.args.get("date", "").strip() or None
    search_query = request.args.get("q", "").strip() or None
    try:
        limit = min(1000, max(1, int(request.args.get("limit", "500"))))
    except ValueError:
        limit = 500
    try:
        since_seq = int(request.args.get("since_seq", "0"))
    except ValueError:
        since_seq = 0

    logs = database.get_attendance_logs(
        date_filter=date_filter,
        search_query=search_query,
        limit=limit,
    )
    stats = database.get_dashboard_stats()
    cam_status = camera.get_status()
    recent_events = camera.get_recent_events(since_seq=since_seq)

    return jsonify(
        {
            "success": True,
            "logs": logs,
            "stats": stats,
            "camera": cam_status,
            "recent_events": recent_events,
            "registered_faces_count": encodings_manager.count(),
        }
    )


@app.route("/export_csv", methods=["GET"])
def export_csv():
    """Export filtered attendance logs as a downloadable CSV file."""
    date_filter = request.args.get("date", "").strip() or None
    search_query = request.args.get("q", "").strip() or None

    logs = database.get_attendance_logs(
        date_filter=date_filter,
        search_query=search_query,
        limit=10000,
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["Log ID", "Timestamp", "Date", "Employee/Student ID", "Name", "Department", "Confidence (%)", "Status"]
    )
    for row in logs:
        writer.writerow(
            [
                row["id"],
                row["timestamp"],
                row["date"],
                row["user_id"],
                row["name"],
                row["department"],
                f"{row['confidence']:.1f}",
                row["status"],
            ]
        )

    csv_bytes = output.getvalue().encode("utf-8-sig")
    suffix = date_filter if date_filter else datetime.now().strftime("%Y-%m-%d")
    filename = f"attendance_logs_{suffix}.csv"

    return Response(
        csv_bytes,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-cache",
        },
    )


@app.route("/api/users", methods=["GET"])
def list_users():
    """List all registered users."""
    users = database.get_all_users()
    return jsonify({"success": True, "users": users, "count": len(users)})


@app.route("/api/users/<path:user_id>", methods=["DELETE"])
def remove_user(user_id: str):
    """Delete a registered user, their reference face image, and cached encoding."""
    deleted = database.delete_user(user_id)
    if not deleted:
        return jsonify({"success": False, "error": f"User '{user_id}' not found."}), 404

    encodings_manager.remove_face(user_id)
    return jsonify(
        {
            "success": True,
            "message": f"Removed {deleted['name']} ({user_id}) from directory and cache.",
            "total_cached_faces": encodings_manager.count(),
        }
    )


@app.route("/registered_faces/<path:filename>", methods=["GET"])
def serve_registered_face(filename: str):
    """Serve stored user thumbnail images while blocking access to .pkl cache files."""
    if filename.endswith(".pkl") or filename.endswith(".tmp") or filename.startswith("."):
        abort(403)
    return send_from_directory(REGISTERED_FACES_DIR, filename)


@app.route("/api/camera/control", methods=["POST"])
def camera_control():
    """Pause, resume, or reconnect the live webcam stream."""
    payload = request.get_json(silent=True) or {}
    action = str(payload.get("action", "")).lower().strip()
    if action == "pause":
        camera.set_paused(True)
    elif action == "resume":
        camera.set_paused(False)
    elif action == "reconnect":
        camera.set_paused(False)
        camera.reconnect()
    else:
        return jsonify({"success": False, "error": "Unsupported camera action."}), 400
    return jsonify({"success": True, "camera": camera.get_status()})


@app.route("/api/settings", methods=["POST"])
def update_settings():
    """Update runtime attendance cooldown and recognition threshold."""
    payload = request.get_json(silent=True) or {}
    if "cooldown_seconds" in payload:
        try:
            cooldown = int(payload["cooldown_seconds"])
            if cooldown < 0 or cooldown > 86400:
                raise ValueError
            camera.set_cooldown(cooldown)
        except (TypeError, ValueError):
            return (
                jsonify({"success": False, "error": "Cooldown must be between 0 and 86400 seconds."}),
                400,
            )

    if "tolerance" in payload:
        try:
            tol = float(payload["tolerance"])
            camera.set_tolerance(tol)
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Invalid tolerance value."}), 400

    return jsonify({"success": True, "camera": camera.get_status()})


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify(
        {
            "status": "ok",
            "cached_faces": encodings_manager.count(),
            "camera": camera.get_status(),
        }
    )


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True)
