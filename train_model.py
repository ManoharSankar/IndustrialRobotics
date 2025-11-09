"""
=====================================================
  YOLO TRAINING SCRIPT – DEFECT DETECTION (CPU-SAFE)
  Works on small SageMaker instances without GPU
=====================================================
"""

# -----------------------------
# STEP 1: IMPORT LIBRARIES
# -----------------------------
import os
import glob
import time
import boto3
from ultralytics import YOLO

# -----------------------------
# STEP 2: CONFIGURATION
# -----------------------------
BUCKET_NAME = "industrialroboticsqualitycontrol"  # ✅ your S3 bucket
PROCESSED_PREFIX = "processed_dataset/"           # location in S3
LOCAL_DATASET_DIR = "processed_dataset"           # local folder
MODEL_OUTPUT_DIR = "runs/train_defect_yolo"
MODEL_TYPE = "yolov8n.pt"                         # small YOLO model
EPOCHS = 20                                       # shorter training for CPU
IMAGE_SIZE = 320                                  # reduced for low memory
BATCH_SIZE = 2
s3 = boto3.client("s3")

# -----------------------------
# STEP 3: DOWNLOAD DATASET
# -----------------------------
def download_processed_dataset(bucket, prefix, local_dir):
    """Download processed dataset from S3 if not present locally."""
    if os.path.exists(local_dir):
        print(" Processed dataset found locally, skipping download.")
        return

    print(f"\n📥 Downloading processed dataset from s3://{bucket}/{prefix}")
    os.makedirs(local_dir, exist_ok=True)

    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            local_path = os.path.join(local_dir, os.path.relpath(key, prefix))
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            s3.download_file(bucket, key, local_path)

    print(" Processed dataset downloaded successfully.\n")

# -----------------------------
# STEP 4: CREATE data.yaml
# -----------------------------
def create_data_yaml(dataset_dir):
    """Generate YOLO data.yaml file dynamically with correct paths."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    class_file = os.path.join(dataset_dir, "classes.txt")

    with open(class_file, "r") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]

    #  Correct absolute paths
    train_path = os.path.abspath(os.path.join(dataset_dir, "images/train"))
    val_path = os.path.abspath(os.path.join(dataset_dir, "images/validation"))

    yaml_content = f"""
train: {train_path}
val: {val_path}
nc: {len(classes)}
names: {classes}
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content.strip())

    print(f" data.yaml created at: {yaml_path}")
    print(f"   → train images: {train_path}")
    print(f"   → val images:   {val_path}")
    return yaml_path

# -----------------------------
# STEP 5: TRAIN YOLO MODEL (CPU SAFE)
# -----------------------------
def train_yolo_model(data_yaml):
    """Train YOLO model safely on a CPU-only instance."""
    print("\n Starting YOLO training (CPU mode)...\n")

    model = YOLO(MODEL_TYPE)

    model.train(
        data=data_yaml,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,          # avoid dataloader threads (saves memory)
        device="cpu",       # force CPU mode
        cache=False,        # don’t cache images in RAM
        project=MODEL_OUTPUT_DIR,
        name="defect_detector_cpu",
        exist_ok=True,
        verbose=True
    )

    print("\n YOLO CPU training completed successfully.\n")

# -----------------------------
# STEP 6: UPLOAD MODEL TO S3
# -----------------------------
def upload_best_model_to_s3(bucket, prefix="trained_models/"):
    """Upload YOLO's best.pt and results.png to S3."""
    print("\n Searching for YOLO output files...")

    time.sleep(5)
    best_files = glob.glob("runs/**/weights/best.pt", recursive=True)
    result_images = glob.glob("runs/**/results.png", recursive=True)

    if not best_files:
        print(" No best.pt found! Check training logs.")
        return None

    best_path = sorted(best_files, key=os.path.getmtime)[-1]
    best_key = os.path.join(prefix, os.path.basename(best_path))
    s3.upload_file(best_path, bucket, best_key)
    print(f" Uploaded best.pt → s3://{bucket}/{best_key}")

    if result_images:
        result_path = sorted(result_images, key=os.path.getmtime)[-1]
        result_key = os.path.join(prefix, os.path.basename(result_path))
        s3.upload_file(result_path, bucket, result_key)
        print(f" Uploaded training results → s3://{bucket}/{result_key}")

    print("🚀 Uploads to S3 complete!\n")
    return best_path

# -----------------------------
# STEP 7: MAIN PIPELINE
# -----------------------------
if __name__ == "__main__":
    print("========================================")
    print("     🔧 YOLO TRAINING PIPELINE (CPU)    ")
    print("========================================")

    #  Download dataset
    download_processed_dataset(BUCKET_NAME, PROCESSED_PREFIX, LOCAL_DATASET_DIR)

    #  Create YAML
    data_yaml_path = create_data_yaml(LOCAL_DATASET_DIR)

    #  Train model
    train_yolo_model(data_yaml_path)

    #  Upload outputs
    upload_best_model_to_s3(BUCKET_NAME)

    print(" Training pipeline completed successfully!")
