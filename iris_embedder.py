"""
iris_embedder.py — Iris / eye-region embedding extractor
=========================================================

Uses the same InceptionResNet V1 from facenet-pytorch as the face embedder,
but applied to a cropped eye region rather than the full face.

Pipeline:
  1. Detect face with MTCNN (robust, handles varied lighting)
  2. From the face bounding box, crop the upper-eye region
     (top 45% of the face vertically, full width)
  3. If no face found, try Haar eye cascade directly on full image
  4. Resize eye crop to 160x160 and run InceptionResNet V1
  5. Compare embeddings with euclidean distance (same metric as face)

Note on iris recognition accuracy:
  True iris recognition uses NIR cameras at close range.  With a regular
  webcam we're doing "eye-region appearance matching" — it's meaningful for
  distinguishing enrolled students from each other, but the rejection
  threshold is set stricter (0.75) than face (0.90) because eye crops are
  noisier and we want to avoid false positives.

Public API:
  iris_ready()                   → (bool, error_str)
  extract_iris_embedding(img)    → (np.ndarray[512], bbox, msg) | (None, None, msg)
"""

import cv2
import numpy as np
from PIL import Image

_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

IRIS_THRESHOLD = 0.75   # stricter than face (0.90) — eye crops are noisier


def iris_ready() -> tuple:
    import embedder
    return embedder.model_ready()


def get_iris_threshold() -> float:
    return IRIS_THRESHOLD


def _detect_eye_region(image_rgb: np.ndarray):
    """
    Find the best eye region.

    Strategy:
      1. Try MTCNN via embedder to find face bbox
      2. Crop upper 45% of face as eye region
      3. Fallback: Haar eye cascade on full image

    Returns (eye_crop_rgb, absolute_bbox) or (None, None).
    """
    import embedder as _emb

    # Try face-first approach
    bbox = _emb.get_face_bbox(image_rgb)
    if bbox is not None:
        fx, fy, fw, fh = bbox
        # Eye region = upper 45% of face height, full width
        eye_h = int(fh * 0.45)
        ex1 = max(0, fx)
        ey1 = max(0, fy)
        ex2 = min(image_rgb.shape[1], fx + fw)
        ey2 = min(image_rgb.shape[0], fy + eye_h)
        eye_crop = image_rgb[ey1:ey2, ex1:ex2]
        if eye_crop.size > 0:
            return eye_crop, (ex1, ey1, ex2 - ex1, ey2 - ey1)

    # Fallback: Haar eye cascade directly
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    eyes = _eye_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=4, minSize=(25, 25)
    )
    if len(eyes) == 0:
        return None, None

    ex, ey, ew, eh = max(eyes, key=lambda e: e[2] * e[3])
    # Add a small margin around the eye
    margin = int(max(ew, eh) * 0.2)
    ex1 = max(0, ex - margin)
    ey1 = max(0, ey - margin)
    ex2 = min(image_rgb.shape[1], ex + ew + margin)
    ey2 = min(image_rgb.shape[0], ey + eh + margin)
    eye_crop = image_rgb[ey1:ey2, ex1:ex2]

    if eye_crop.size == 0:
        return None, None
    return eye_crop, (ex1, ey1, ex2 - ex1, ey2 - ey1)


def extract_iris_embedding(image_rgb: np.ndarray) -> tuple:
    """
    Extract iris embedding from an RGB image.

    Returns
    -------
    (np.ndarray[512], bbox_tuple, "OK")  on success
    (None, None, error_message)          on failure
    """
    import embedder as _emb
    import torch

    ok, err = _emb.model_ready()
    if not ok:
        return None, None, err

    eye_crop, bbox = _detect_eye_region(image_rgb)
    if eye_crop is None:
        return None, None, "No eye detected. Face the camera, open eyes wide."

    try:
        # Resize to 160x160 (InceptionResNet input size)
        pil = Image.fromarray(eye_crop.astype("uint8")).convert("RGB")
        pil = pil.resize((160, 160), Image.BILINEAR)

        import torchvision.transforms as T
        transform = T.Compose([
            T.ToTensor(),                                    # [0,1]
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]), # [-1,1]
        ])
        t = transform(pil).unsqueeze(0)   # (1, 3, 160, 160)

        # Use the same InceptionResNet from embedder
        with torch.no_grad():
            emb = _emb._resnet(t)   # (1, 512)

        return emb[0].cpu().numpy().astype(np.float32), bbox, "OK"

    except Exception as e:
        return None, None, f"Iris embedding failed: {e}"
