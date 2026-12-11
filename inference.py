"""Inferensi prototipe deteksi melanoma (tanpa Streamlit).

Pipeline identik dengan notebooks/02_train.ipynb (dan 03_test_evaluation.ipynb):
decode TF (channels=3) -> float32 -> resize "crop" (sisi pendek 256 -> center crop 224)
-> round + clip 0..255 + cast uint8 (seperti cache tf.data) -> float32
-> flip TTA (asli, H, V, HV) -> resnet50.preprocess_input -> model -> rata-rata probabilitas.

Pillow hanya dipakai untuk memvalidasi bahwa berkas benar-benar citra JPEG/PNG yang utuh.
"""
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent / "model"
CONFIG = json.loads((MODEL_DIR / "model_info.json").read_text())
THRESHOLD = CONFIG["threshold"]
IMG = CONFIG["IMG_SIZE"]
SUPPORTED_FORMATS = {"JPEG", "PNG"}
TTA_FLIPS = (None, "h", "v", "hv")  # urutan sama dengan notebook 02

PREPROCESS = {  # disalin dari notebook 02
    "resnet50": keras.applications.resnet50.preprocess_input,
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
    "efficientnetb0": keras.applications.efficientnet.preprocess_input,
}[CONFIG["MODEL"]]


class InvalidImageError(ValueError):
    """Berkas bukan citra, rusak, atau formatnya tidak didukung."""


def load_model(path=MODEL_DIR / "best_model.keras"):
    return keras.models.load_model(path, compile=False)


def validate_image(data: bytes) -> str:
    """Kembalikan format citra ('JPEG'/'PNG') atau raise InvalidImageError. Dicek dari isi, bukan ekstensi."""
    if not data:
        raise InvalidImageError("Berkas kosong.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # verify() tidak mendeteksi citra terpotong; load() mendekode penuh
    except Exception as e:  # noqa: BLE001 - semua kegagalan Pillow = berkas tidak valid
        raise InvalidImageError("Berkas bukan citra yang valid atau citra rusak.") from e
    if fmt not in SUPPORTED_FORMATS:
        raise InvalidImageError(f"Format citra {fmt} tidak didukung (hanya JPG/JPEG/PNG).")
    return fmt


def load_image(data: bytes, fmt: str):
    """load_image notebook 02, dengan sumber bytes (bukan path). Logika resize tidak diubah."""
    decode = tf.io.decode_png if fmt == "PNG" else tf.io.decode_jpeg
    try:
        img = decode(data, channels=3)
    except tf.errors.OpError as e:
        raise InvalidImageError("Citra tidak dapat didekode.") from e
    img = tf.cast(img, tf.float32)
    if CONFIG["RESIZE"] == "stretch":
        return tf.image.resize(img, (IMG, IMG), method="bilinear")
    # crop: sisi terpendek -> CROP_RESIZE, lalu center crop IMG x IMG
    h, w = tf.cast(tf.shape(img)[0], tf.float32), tf.cast(tf.shape(img)[1], tf.float32)
    scale = CONFIG["CROP_RESIZE"] / tf.minimum(h, w)
    new_hw = tf.cast(tf.round(tf.stack([h * scale, w * scale])), tf.int32)
    img = tf.image.resize(img, new_hw, method="bilinear")
    top, left = (new_hw[0] - IMG) // 2, (new_hw[1] - IMG) // 2
    return img[top:top + IMG, left:left + IMG, :]


def to_cached_float(img):
    """Sama dengan cache notebook 02: round + clip 0..255 -> uint8, lalu kembali ke float32."""
    to_uint8 = tf.cast(tf.round(tf.clip_by_value(img, 0, 255)), tf.uint8)
    return tf.cast(to_uint8, tf.float32)


def flip_preprocess(x, flip=None):
    """Isi fungsi f() di finish() notebook 02 (tanpa label)."""
    if flip in ("h", "hv"):
        x = tf.image.flip_left_right(x)
    if flip in ("v", "hv"):
        x = tf.image.flip_up_down(x)
    return PREPROCESS(x)


def predict_proba(model, data: bytes) -> float:
    """Probabilitas melanoma dari bytes berkas (TTA 4 flip jika CONFIG['TTA'])."""
    fmt = validate_image(data)
    x = to_cached_float(load_image(data, fmt))
    flips = TTA_FLIPS if CONFIG["TTA"] else (None,)
    probs = [model.predict(flip_preprocess(x, f)[None], verbose=0).ravel() for f in flips]
    return float(np.mean(probs, axis=0)[0])


def classify(prob: float, threshold: float = THRESHOLD) -> str:
    return "Melanoma" if prob >= threshold else "Non-melanoma"
