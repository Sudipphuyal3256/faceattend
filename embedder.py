"""
embedder.py — Face detection and embedding extraction
=====================================================

Uses facenet-pytorch:
  • MTCNN         — multi-scale face detector, handles varied lighting/distance/angle
  • InceptionResNet V1 (VGGFace2) — 512-d face embeddings trained on 3.3 million faces

Why this works for unknown rejection:
  The VGGFace2-trained model has tight, well-separated clusters in embedding
  space.  Euclidean distance between the same person's photos is typically
  0.4–0.8.  Different people land at 1.0+.  Threshold 0.90 gives reliable
  unknown rejection without retraining anything.

Public API (unchanged from previous embedder.py):
  model_ready()           → (bool, error_str)
  get_threshold()         → float  (euclidean distance threshold)
  is_face_recognition_mode() → bool (always True with facenet-pytorch)
  get_face_bbox(img_rgb)  → (x,y,w,h) | None
  extract_embedding(img_rgb) → (np.ndarray[512], bbox, msg) | (None, None, msg)
"""

import os
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load facenet-pytorch ───────────────────────────────────────────────────────

_mtcnn   = None   # MTCNN face detector
_resnet  = None   # InceptionResNet V1 embedding model
_ready   = False
_load_error = ""

FACE_THRESHOLD = 0.90   # euclidean distance — below = same person, above = unknown
                         # well-validated for VGGFace2-pretrained InceptionResNet V1

def _load():
    global _mtcnn, _resnet, _ready, _load_error
    if _ready:
        return True, ""
    if _load_error:
        return False, _load_error

    try:
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # MTCNN — face detector
        # keep_all=False  → return only the largest/most confident face per image
        # post_process=False → return cropped face as tensor in 0-255 range
        _mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],   # P/R/O stage confidence
            factor=0.709,
            post_process=False,
            keep_all=False,
            device=device,
        )

        # InceptionResNet V1 pretrained on VGGFace2 (3.3M face images)
        # eval() mode — no dropout, deterministic output
        _resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

        _ready = True
        print(f"[embedder] ✓ facenet-pytorch loaded on {device}.")
        return True, ""

    except ImportError:
        _load_error = (
            "facenet-pytorch not installed.\n"
            "Run: pip install facenet-pytorch\n"
            "(PyTorch is already installed — this should take under a minute.)"
        )
        return False, _load_error
    except Exception as e:
        _load_error = f"facenet-pytorch load error: {e}"
        return False, _load_error


# ── Public API ────────────────────────────────────────────────────────────────

def model_ready() -> tuple:
    return _load()


def get_threshold() -> float:
    """
    Euclidean distance threshold for InceptionResNet V1 (VGGFace2).
    Below threshold = same person.  Above = unknown / different person.
    0.90 is conservative — minimises false positives (strangers being matched).
    """
    return FACE_THRESHOLD


def is_face_recognition_mode() -> bool:
    """Always True — we always use euclidean distance."""
    return True


def get_face_bbox(image_rgb: np.ndarray):
    """
    Detect the largest face in an RGB image.
    Returns (x, y, w, h) in pixel coordinates, or None.
    """
    ok, _ = _load()
    if not ok:
        return None

    try:
        pil  = Image.fromarray(image_rgb.astype("uint8"))
        boxes, probs = _mtcnn.detect(pil)
        if boxes is None or len(boxes) == 0:
            return None
        # Take the box with highest confidence
        best = int(np.argmax(probs))
        x1, y1, x2, y2 = [int(v) for v in boxes[best]]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_rgb.shape[1], x2)
        y2 = min(image_rgb.shape[0], y2)
        return (x1, y1, x2 - x1, y2 - y1)
    except Exception:
        return None


def extract_embedding(image_rgb: np.ndarray) -> tuple:
    """
    Detect face → align → embed with InceptionResNet V1.

    Returns
    -------
    (embedding: np.ndarray[512], bbox: tuple|None, "OK")  on success
    (None, None, error_message)                           on failure

    bbox is (x, y, w, h) in pixel coordinates.
    """
    ok, err = _load()
    if not ok:
        return None, None, err

    try:
        import torch

        pil = Image.fromarray(image_rgb.astype("uint8"))

        # MTCNN returns aligned, cropped face tensor or None
        face_tensor, prob = _mtcnn(pil, return_prob=True)

        bbox = get_face_bbox(image_rgb)   # also get coordinates for overlay

        if face_tensor is None:
            return None, None, "No face detected."

        if prob < 0.85:
            return None, None, f"Face confidence too low ({prob:.2f}) — move closer."

        # Normalise to [-1, 1] for InceptionResNet (expects (3,160,160) in that range)
        face_tensor = (face_tensor.float() / 127.5) - 1.0

        with torch.no_grad():
            emb = _resnet(face_tensor.unsqueeze(0))   # (1, 512)

        return emb[0].cpu().numpy().astype(np.float32), bbox, "OK"

    except Exception as e:
        return None, None, f"Embedding failed: {e}"
