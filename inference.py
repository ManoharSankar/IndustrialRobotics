"""
=====================================================
 inference.py – YOLO Defect Detection Inference Script
 - Loads YOLO model (best.pt) directly from S3
 - Works in SageMaker notebook or as standalone script
 - Uploads itself to S3 after testing
=====================================================
"""

import os
import io
import json
import base64
import boto3
from PIL import Image
from ultralytics import YOLO

# --------------------------------------------------
# Configuration
# --------------------------------------------------
S3_BUCKET = "industrialroboticsqualitycontrol"
S3_MODEL_KEY = "trained_models/best.pt"
S3_SCRIPT_KEY = "model_code/inference.py"
LOCAL_MODEL_PATH = "/tmp/best.pt"  # Temporary model location
LOCAL_SCRIPT_PATH = "inference.py"  # Expected local path

s3 = boto3.client("s3")

# --------------------------------------------------
#  MODEL LOADING
# --------------------------------------------------
def model_fn(model_dir):
    """Load YOLO model from S3 bucket or local directory."""
    if not os.path.exists(LOCAL_MODEL_PATH):
        print(f"⬇️ Downloading YOLO model from s3://{S3_BUCKET}/{S3_MODEL_KEY}")
        s3.download_file(S3_BUCKET, S3_MODEL_KEY, LOCAL_MODEL_PATH)
        print(" Model downloaded from S3.")

    print(f"🔹 Loading YOLO model from {LOCAL_MODEL_PATH}")
    model = YOLO(LOCAL_MODEL_PATH)
    model.fuse()
    print("YOLO model loaded and fused successfully.")
    return model


# --------------------------------------------------
# INPUT PARSING
# --------------------------------------------------
def input_fn(request_body, request_content_type):
    """Parse base64 image input from JSON request."""
    if request_content_type == "application/json":
        try:
            data = json.loads(request_body)
            image_b64 = data.get("image", None)
            if not image_b64:
                raise ValueError("Missing 'image' field in request JSON.")
            image_bytes = base64.b64decode(image_b64)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Error parsing input data: {e}")
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
def predict_fn(input_data, model):
    """Run YOLO inference."""
    print("Running inference...")
    results = model.predict(
        source=input_data,
        save=False,
        imgsz=512,
        conf=0.25,
        verbose=False
    )
    print("✅ Inference complete.")
    return results[0].tojson()


# --------------------------------------------------
#  OUTPUT FORMATTING
# --------------------------------------------------
def output_fn(prediction, accept):
    """Format prediction output as JSON."""
    return prediction, "application/json"


# --------------------------------------------------
#  MAIN EXECUTION (for testing + upload)
# --------------------------------------------------
if __name__ == "__main__":
    print("\n Starting local test of inference.py and upload to S3...\n")

    # Test model load
    model = model_fn(".")

    #  Detect if running inside a notebook or script
    if os.path.exists(LOCAL_SCRIPT_PATH):
        script_path = LOCAL_SCRIPT_PATH
    else:
        script_path = "/tmp/inference.py"
        # Write this same code block safely for upload
        code = """<PLACEHOLDER_FOR_SCRIPT_CONTENT>"""
        with open(script_path, "w") as f:
            f.write(code)
        print(f"📝 Created temporary script file at {script_path}")

    # Upload to S3
    print(f" Uploading {script_path} to s3://{S3_BUCKET}/{S3_SCRIPT_KEY}")
    s3.upload_file(script_path, S3_BUCKET, S3_SCRIPT_KEY)
    print(f" Uploaded successfully to s3://{S3_BUCKET}/{S3_SCRIPT_KEY}")
