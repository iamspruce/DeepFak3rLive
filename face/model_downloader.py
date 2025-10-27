# face/model_downloader_face.py

import os
import requests
from pathlib import Path

# --- Configuration ---
MODELS_DIR = Path(__file__).resolve().parent / "models"


MODEL_MANIFEST = {
   "inswapper_128_fp16.onnx": {
        "url": "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx?download=true",
        "description": "The main face swapping model (High Quality).",
    },
    "codeformer.onnx": {
        "url": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx",
        "description": "Face enhancement model.",
    },
}

def download_file(url, destination_path):
    """Downloads a file with a progress bar."""
    print(f"Downloading {destination_path.name}...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get('content-length', 0))
        with open(destination_path, 'wb') as f:
            downloaded = 0
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                if total_size > 0:
                    downloaded += len(chunk)
                    progress = (downloaded / total_size) * 100
                    print(f"\r  -> Progress: {progress:.2f}%", end="")
            print()

def download_models():
    """Checks for and downloads all required face models."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    for model_name, model_info in MODEL_MANIFEST.items():
        destination = MODELS_DIR / model_name
        if not os.path.exists(destination):
            print(f"Model '{model_name}' not found.")
            download_file(model_info["url"], destination)
        else:
            print(f"Model '{model_name}' already exists.")
            
  