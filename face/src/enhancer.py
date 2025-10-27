# backends/face/src/core/enhancer.py (Rewritten to use CodeFormer ONNX)

import os
import numpy as np
import cv2
import logging
import onnxruntime as ort

from .typing import Frame
from . import config
from .utilities import conditional_download
from .analyzer import get_face_analyser, get_one_face 

# Module-level variable to hold the loaded session
CODEFORMER_SESSION = None
logger = logging.getLogger(__name__)

def load_face_enhancer() -> None:
    """
    Downloads and loads the CodeFormer ONNX model into memory.
    """
    global CODEFORMER_SESSION
    if CODEFORMER_SESSION is not None:
        return

    model_filename = "codeformer.onnx"
    model_path = os.path.join(config.MODELS_DIR, model_filename)
    model_url = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx"
    
    logger.info("Checking for face restoration model (CodeFormer ONNX)...")
    if not os.path.exists(model_path):
        conditional_download(config.MODELS_DIR, [model_url])
        logger.info(f"Downloaded CodeFormer ONNX to {model_path}")
    
    logger.info("Loading face restoration model (CodeFormer ONNX)...")
    try:
        # Auto-select providers (GPU if available)
        
        CODEFORMER_SESSION = ort.InferenceSession(model_path, providers=config.EXECUTION_PROVIDERS)
        logger.info(f"CodeFormer ONNX loaded successfully with providers: {CODEFORMER_SESSION.get_providers()}")
    except Exception as e:
        logger.error(f"Could not load CodeFormer ONNX model: {e}")
        CODEFORMER_SESSION = None

def enhance_face(target_frame: Frame) -> Frame:
    """
    Enhances faces in the target frame using CodeFormer ONNX.
    Detects faces, crops, enhances, and blends back. Returns original if model isn't loaded.
    """
    if CODEFORMER_SESSION is None:
        logger.warning("CodeFormer session not loaded; skipping enhancement")
        return target_frame
    
    start_time = time.time()
    try:
        # Step 1: Detect face bbox (reuse analyzer)
        face = get_one_face(target_frame)
        if not face or not hasattr(face, 'bbox'):
            logger.debug("No face detected for enhancement")
            return target_frame
        
        x1, y1, x2, y2 = map(int, face.bbox)
        # Ensure bbox is within frame bounds
        h, w = target_frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # Step 2: Crop face ROI (with padding for better restoration)
        pad = 10
        x1_pad = max(0, x1 - pad)
        y1_pad = max(0, y1 - pad)
        x2_pad = min(w, x2 + pad)
        y2_pad = min(h, y2 + pad)
        roi = target_frame[y1_pad:y2_pad, x1_pad:x2_pad]
        
        if roi.size == 0:
            return target_frame
        
        # Step 3: Preprocess for CodeFormer ONNX
        # Resize to model input size if needed (CodeFormer expects ~512x512, but flexible)
        roi_resized = cv2.resize(roi, (512, 512))  # Square for simplicity
        # Normalize: BGR -> RGB, then to tensor [0,1], mean/std (CodeFormer: [0.5]*3 std=1? Standard ImageNet-ish)
        roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)
        roi_norm = roi_rgb.astype(np.float32) / 255.0
        # Add batch dim: (1, 3, H, W)
        input_tensor = np.transpose(roi_norm, (2, 0, 1))[np.newaxis, ...]
        
        # Fidelity weight (w): 0.5 for balanced restoration (higher = more original)
        w = np.array([0.5], dtype=np.float32)
        
        # Step 4: Run inference
        inputs = {'input': input_tensor, 'w': w}
        outputs = CODEFORMER_SESSION.run(None, inputs)
        restored = outputs[0][0]  # Assume first output is restored face
        
        # Step 5: Postprocess
        # Denormalize, RGB -> BGR, resize back to ROI
        restored = np.clip(restored * 255.0, 0, 255).astype(np.uint8)
        restored_bgr = cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)
        restored_resized = cv2.resize(restored_bgr, (x2_pad - x1_pad, y2_pad - y1_pad))
        
        # Step 6: Blend back (simple alpha blend; for seamless, use cv2.seamlessClone)
        mask = np.zeros_like(target_frame)
        mask[y1_pad:y2_pad, x1_pad:x2_pad] = 255
        result_frame = cv2.addWeighted(target_frame, 0.3, restored_resized, 0.7, 0, mask=mask)
        
        logger.debug(f"Enhancement time: {(time.time() - start_time)*1000:.1f}ms")
        return result_frame
        
    except Exception as e:
        logger.error(f"Failed to enhance face with CodeFormer: {e}")
        return target_frame