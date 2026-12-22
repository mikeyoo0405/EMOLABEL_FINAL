"""Fail setup if the local CPU models cannot actually load."""
from pathlib import Path
import cv2
import bridge  # Configure local model paths before importing the lab modules.
from app import gender
from emolabel2.av_worker import encoder

root = Path(__file__).resolve().parents[1]
detector = cv2.FaceDetectorYN_create(str(root / "models/face_detection_yunet_2023mar.onnx"), "", (320, 320))
if detector is None:
    raise RuntimeError("YuNet unavailable")
encoder()
gender._load_model()
if gender._model is None:
    raise RuntimeError("Gender model unavailable")
print("Loaded YuNet, ECAPA and wav2vec2.")
