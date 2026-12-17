import io
import os
import pickle
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTERED_FACES_DIR = os.path.join(BASE_DIR, "registered_faces")
ENCODINGS_FILE = os.path.join(REGISTERED_FACES_DIR, "encodings.pkl")

# dlib's C++ detector/predictor/encoder singletons inside face_recognition are NOT thread-safe.
# All threads must serialize face_recognition calls through DLIB_LOCK.
DLIB_LOCK = threading.RLock()


def sanitize_filename(value: str) -> str:
    """Convert an arbitrary user_id into a safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", value.strip())
    return cleaned or "user"


class EncodingsManager:
    """Thread-safe manager for 128-d face encodings cached in a pickle file."""

    def __init__(
        self,
        faces_dir: str = REGISTERED_FACES_DIR,
        cache_path: str = ENCODINGS_FILE,
    ) -> None:
        self.faces_dir = faces_dir
        self.cache_path = cache_path
        self._lock = threading.RLock()
        # Maps user_id -> {"user_id", "name", "department", "image_path", "encoding"}
        self._records: Dict[str, Dict[str, Any]] = {}
        os.makedirs(self.faces_dir, exist_ok=True)
        self.load_encodings()

    def load_encodings(self) -> int:
        """Load cached encodings from disk if available."""
        with self._lock:
            if not os.path.exists(self.cache_path):
                self._records = {}
                return 0
            try:
                with open(self.cache_path, "rb") as f:
                    data = pickle.load(f)
                if isinstance(data, dict):
                    self._records = data
                else:
                    self._records = {}
            except Exception as exc:
                print(f"[EncodingsManager] Failed to load {self.cache_path}: {exc}")
                self._records = {}
            return len(self._records)

    def save_encodings(self) -> None:
        """Atomically persist the encodings cache to disk."""
        with self._lock:
            os.makedirs(self.faces_dir, exist_ok=True)
            tmp_path = f"{self.cache_path}.tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(self._records, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, self.cache_path)

    def _decode_and_prepare_image(self, image_bytes: bytes) -> Tuple[np.ndarray, bytes]:
        """
        Decode image bytes, apply EXIF orientation, resize oversized photos,
        and return (rgb_uint8_array, normalized_jpeg_bytes).
        """
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid or unsupported image file: {exc}") from exc

        max_dim = 800
        width, height = pil_img.size
        if max(width, height) > max_dim:
            scale = max_dim / float(max(width, height))
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

        rgb_array = np.ascontiguousarray(np.array(pil_img, dtype=np.uint8))

        out_buf = io.BytesIO()
        pil_img.save(out_buf, format="JPEG", quality=92)
        return rgb_array, out_buf.getvalue()

    def compute_encoding(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        Detect and compute the 128-d face encoding from an RGB numpy array.
        Raises ValueError if zero or multiple faces are detected.
        """
        with DLIB_LOCK:
            locations = face_recognition.face_locations(rgb_image, model="hog")
            if not locations:
                # Retry with 2x upsampling in case the face is relatively small
                locations = face_recognition.face_locations(
                    rgb_image, number_of_times_to_upsample=2, model="hog"
                )

        if not locations:
            raise ValueError(
                "No face detected in the provided photo. Ensure the face is well-lit and clearly visible."
            )

        if len(locations) > 1:
            raise ValueError(
                f"Detected {len(locations)} faces in the photo. Please provide an image with only one person."
            )

        with DLIB_LOCK:
            encodings = face_recognition.face_encodings(
                rgb_image, known_face_locations=locations, num_jitters=1
            )
        if not encodings:
            raise ValueError("Unable to extract facial features. Please try another photo.")

        return np.asarray(encodings[0], dtype=np.float64)

    def register_face(
        self,
        user_id: str,
        name: str,
        department: str,
        image_bytes: bytes,
    ) -> Dict[str, Any]:
        """
        Validate a face image, compute its 128-d encoding, save the reference image,
        and immediately update the in-memory and .pkl encoding cache.
        """
        rgb_image, normalized_jpeg = self._decode_and_prepare_image(image_bytes)
        encoding = self.compute_encoding(rgb_image)

        safe_id = sanitize_filename(user_id)
        filename = f"{safe_id}.jpg"
        file_path = os.path.join(self.faces_dir, filename)

        with open(file_path, "wb") as f:
            f.write(normalized_jpeg)

        with self._lock:
            self._records[user_id] = {
                "user_id": user_id,
                "name": name,
                "department": department,
                "image_path": filename,
                "encoding": encoding,
            }
            self.save_encodings()

        return {
            "user_id": user_id,
            "name": name,
            "department": department,
            "image_path": filename,
        }

    def remove_face(self, user_id: str) -> bool:
        """Remove a user's encoding from the cache and delete their saved image."""
        with self._lock:
            record = self._records.pop(user_id, None)
            if record is not None:
                self.save_encodings()
                img_name = record.get("image_path")
                if img_name:
                    img_full = os.path.join(self.faces_dir, img_name)
                    if os.path.exists(img_full):
                        try:
                            os.remove(img_full)
                        except OSError:
                            pass
                return True
            return False

    def sync_with_users(self, db_users: List[Dict[str, Any]]) -> int:
        """
        Ensure cache stays consistent with database users:
        - Prune stale cache entries not in DB.
        - Re-encode missing cache entries if their image exists in registered_faces/.
        """
        db_map = {u["user_id"]: u for u in db_users}
        changed = False

        with self._lock:
            stale_ids = [uid for uid in self._records if uid not in db_map]
            for uid in stale_ids:
                self._records.pop(uid, None)
                changed = True

            for uid, user in db_map.items():
                if uid not in self._records:
                    img_rel = user.get("image_path", "")
                    img_path = os.path.join(self.faces_dir, img_rel)
                    if img_rel and os.path.exists(img_path):
                        try:
                            with open(img_path, "rb") as f:
                                rgb_img, _ = self._decode_and_prepare_image(f.read())
                            enc = self.compute_encoding(rgb_img)
                            self._records[uid] = {
                                "user_id": uid,
                                "name": user["name"],
                                "department": user["department"],
                                "image_path": img_rel,
                                "encoding": enc,
                            }
                            changed = True
                        except Exception as exc:
                            print(f"[EncodingsManager] Could not re-encode {uid}: {exc}")

            if changed:
                self.save_encodings()

            return len(self._records)

    def get_known_data(self) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
        """Return a thread-safe snapshot of (encodings_list, metadata_list)."""
        with self._lock:
            encodings: List[np.ndarray] = []
            metadata: List[Dict[str, Any]] = []
            for rec in self._records.values():
                enc = rec.get("encoding")
                if enc is not None:
                    encodings.append(enc)
                    metadata.append(
                        {
                            "user_id": rec["user_id"],
                            "name": rec["name"],
                            "department": rec["department"],
                            "image_path": rec.get("image_path", ""),
                        }
                    )
            return encodings, metadata

    def count(self) -> int:
        with self._lock:
            return len(self._records)
