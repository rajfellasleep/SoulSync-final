# web_api.py
# Minimal web API that wraps your existing MoveNet + XGBoost backend.

import io
from typing import List

import cv2
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

# Reuse constants from your backend
MODEL_URL = "https://tfhub.dev/google/movenet/singlepose/thunder/4"
INPUT_SIZE = 256

KEYPOINT_NAMES = [
    "nose","left_eye","right_eye","left_ear","right_ear",
    "left_shoulder","right_shoulder","left_elbow","right_elbow",
    "left_wrist","right_wrist","left_hip","right_hip",
    "left_knee","right_knee","left_ankle","right_ankle"
]

class InferenceResponse(BaseModel):
    pose: str
    confidence: float
    no_human: bool
    cues: List[str]

app = FastAPI()

# Allow your frontend (localhost) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in dev, allow all; in prod, restrict
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Load existing model pack ----------

MODEL_PATH = "pose_cls_xgboost.joblib"
TFLITE_PATH = "movenet_thunder.tflite"

pack = joblib.load(MODEL_PATH)
model = pack["model"]
feature_names = pack["features"]
label_encoder = pack.get("labels", None)
use_scores = pack.get("use_scores", False)
meta = pack.get("metadata", {})
class_names = meta.get("class_names")
if not class_names and label_encoder is not None:
    try:
        class_names = label_encoder.inverse_transform(model.classes_).tolist()
    except Exception:
        class_names = [str(c) for c in getattr(model, "classes_", [])]

# ---------- Load MoveNet TFLite ----------

interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
interpreter.allocate_tensors()
in_details = interpreter.get_input_details()[0]
out_details = interpreter.get_output_details()[0]
input_size = int(in_details["shape"][1])

def run_movenet(img_bgr: np.ndarray) -> np.ndarray:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = tf.image.resize_with_pad(tf.expand_dims(img_rgb, 0), input_size, input_size)
    tensor = img_resized.numpy().astype(in_details["dtype"])
    interpreter.set_tensor(in_details["index"], tensor)
    interpreter.invoke()
    out = interpreter.get_tensor(out_details["index"])
    return out[0, 0]  # [17,3] (y,x,score)

def build_features_from_kps(kps: np.ndarray, kp_min: float = 0.0) -> dict:
    feats = {name: np.nan for name in feature_names}
    for i, name in enumerate(KEYPOINT_NAMES):
        y, x, score = kps[i]
        use_val = (score >= kp_min)
        yv = float(y) if use_val else np.nan
        xv = float(x) if use_val else np.nan
        if f"{name}_y" in feats:
            feats[f"{name}_y"] = yv
        if f"{name}_x" in feats:
            feats[f"{name}_x"] = xv
        if use_scores and f"{name}_score" in feats:
            feats[f"{name}_score"] = float(score)
    return feats

def compute_angle(a, b, c):
    a, b, c = np.array(a, np.float32), np.array(b, np.float32), np.array(c, np.float32)
    v1, v2 = a - b, c - b
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cosang = np.clip(np.dot(v1, v2) / denom, -1, 1)
    return float(np.degrees(np.arccos(cosang)))

def generic_cues(kps: np.ndarray, kp_thresh: float = 0.3):
    cues = []
    idx = {n:i for i,n in enumerate(KEYPOINT_NAMES)}
    def ok(n): return kps[idx[n]][2] >= kp_thresh
    # Shoulders level
    if ok("left_shoulder") and ok("right_shoulder"):
        if abs(kps[idx["left_shoulder"]][0] - kps[idx["right_shoulder"]][0]) > 0.05:
            cues.append("Level your shoulders")
    # Arms straight-ish
    for side in ["left","right"]:
        sh, el, wr = f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"
        if ok(sh) and ok(el) and ok(wr):
            ang = compute_angle(kps[idx[sh]][:2], kps[idx[el]][:2], kps[idx[wr]][:2])
            if ang < 160:
                cues.append(f"Straighten your {side} arm")
    # Hips level
    if ok("left_hip") and ok("right_hip"):
        if abs(kps[idx["left_hip"]][0] - kps[idx["right_hip"]][0]) > 0.06:
            cues.append("Level your hips")
    return cues[:3]

@app.post("/infer", response_model=InferenceResponse)
async def infer(file: UploadFile = File(...)):
    # Read image bytes
    data = await file.read()
    img_pil = Image.open(io.BytesIO(data)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # Pose estimation
    kps = run_movenet(img_bgr)
    scores = kps[:, 2]
    num_conf = int(np.sum(scores >= 0.2))
    avg_score = float(np.mean(scores))
    no_person = (num_conf < 6) or (avg_score < 0.18)

    if no_person:
        return InferenceResponse(
            pose="no_human",
            confidence=0.0,
            no_human=True,
            cues=["No human detected in the frame."]
        )

    # Features and classification
    feats = build_features_from_kps(kps, kp_min=0.0)
    X = pd.DataFrame([feats], columns=feature_names)
    proba = model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    pose = class_names[idx] if class_names and idx < len(class_names) else str(idx)
    conf = float(proba[idx])

    cues = generic_cues(kps, kp_thresh=0.3)

    return InferenceResponse(
        pose=pose,
        confidence=conf,
        no_human=False,
        cues=cues
    )

@app.get("/")
def root():
    return {"status": "ok", "message": "YogaIntelliJ inference API"}