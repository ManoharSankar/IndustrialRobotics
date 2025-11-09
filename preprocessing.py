"""
=====================================================
  PREPROCESSING SCRIPT FOR NEU SURFACE DEFECT DATASET
  - Downloads raw dataset from S3
  - Cleans, resizes, and normalizes images
  - Converts Pascal VOC XML annotations to YOLO format
  - Uploads processed dataset back to S3
=====================================================
"""

# -----------------------------
# STEP 1: IMPORT LIBRARIES
# -----------------------------
import os
import cv2
import boto3
import xml.etree.ElementTree as ET
from tqdm import tqdm

# -----------------------------
# STEP 2: CONFIGURATION
# -----------------------------
BUCKET_NAME = "industrialroboticsqualitycontrol"         # Replace this
RAW_PREFIX = "raw_dataset/"              # Folder in S3 with raw data
PROCESSED_PREFIX = "processed_dataset/"  # Output folder in S3
IMAGE_SIZE = 512                         # Resize all images to 512x512

#  Correct class list for NEU dataset
CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled_in_scale",
    "scratches"
]

s3 = boto3.client("s3")

# -----------------------------
# STEP 3: DOWNLOAD RAW DATASET
# -----------------------------
def download_from_s3(bucket, prefix, local_dir):
    """Download all files from S3 folder to local directory."""
    print(f"\n Downloading raw dataset from s3://{bucket}/{prefix}")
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
    print(" Raw dataset downloaded successfully.\n")

# -----------------------------
# STEP 4: IMAGE + XML UTILITIES
# -----------------------------
def convert_to_yolo(size, box):
    """Convert Pascal VOC bounding box to YOLO normalized format."""
    dw, dh = 1.0 / size[0], 1.0 / size[1]
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x_center * dw, y_center * dh, w * dw, h * dh

def parse_xml(xml_file, img_w, img_h):
    """Extract bounding boxes and labels from an XML annotation file."""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    results = []

    for obj in root.findall("object"):
        label = obj.find("name").text.strip().lower()
        if label not in CLASSES:
            continue
        cls_id = CLASSES.index(label)
        box = obj.find("bndbox")
        xmin = int(box.find("xmin").text)
        xmax = int(box.find("xmax").text)
        ymin = int(box.find("ymin").text)
        ymax = int(box.find("ymax").text)
        results.append((cls_id, *convert_to_yolo((img_w, img_h), (xmin, xmax, ymin, ymax))))
    return results

# -----------------------------
# STEP 5: PROCESS EACH SPLIT
# -----------------------------
def process_split(local_raw, local_processed, split_name):
    """
    Process one dataset split (train or validation):
    - Resize & normalize images
    - Convert XML annotations to YOLO TXT format
    """
    print(f"  Processing {split_name} data...")

    img_dir = os.path.join(local_raw, split_name, "images")
    ann_dir = os.path.join(local_raw, split_name, "annotations")

    out_img_dir = os.path.join(local_processed, "images", split_name)
    out_lbl_dir = os.path.join(local_processed, "labels", split_name)
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    total_images = 0
    total_labels = 0

    for cls_name in os.listdir(img_dir):
        class_path = os.path.join(img_dir, cls_name)
        if not os.path.isdir(class_path):
            continue

        for img_name in tqdm(os.listdir(class_path), desc=f"{split_name}/{cls_name}"):
            if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            img_path = os.path.join(class_path, img_name)
            xml_path = os.path.join(ann_dir, os.path.splitext(img_name)[0] + ".xml")

            img = cv2.imread(img_path)
            if img is None:
                print(f" Skipping unreadable image: {img_path}")
                continue

            total_images += 1
            h, w = img.shape[:2]
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if len(img.shape) == 2 else img
            img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img_norm = img_resized / 255.0

            # Save processed image
            out_img_path = os.path.join(out_img_dir, img_name)
            cv2.imwrite(out_img_path, (img_norm * 255).astype("uint8"))

            # Save YOLO labels
            if os.path.exists(xml_path):
                boxes = parse_xml(xml_path, w, h)
                if boxes:
                    out_label_path = os.path.join(out_lbl_dir, os.path.splitext(img_name)[0] + ".txt")
                    with open(out_label_path, "w") as f:
                        for box in boxes:
                            f.write(" ".join(map(str, box)) + "\n")
                    total_labels += 1
                else:
                    print(f" No bounding boxes in {xml_path}")
            else:
                print(f" Missing annotation: {xml_path}")

    #  Add .keep file so S3 always shows this folder
    open(os.path.join(out_lbl_dir, ".keep"), "w").close()

    print(f"\n {split_name} summary: {total_images} images processed, {total_labels} labels created.\n")

# -----------------------------
# STEP 6: UPLOAD TO S3
# -----------------------------
def upload_to_s3(local_dir, bucket, prefix):
    """Upload processed dataset (including .keep files) to S3."""
    print(f"\n Uploading processed dataset to s3://{bucket}/{prefix}")
    for root, _, files in os.walk(local_dir):
        for file in files:
            local_path = os.path.join(root, file)
            relative_path = os.path.relpath(local_path, local_dir)
            s3_key = os.path.join(prefix, relative_path).replace("\\", "/")
            s3.upload_file(local_path, bucket, s3_key)
    print(" Upload complete.\n")

# -----------------------------
# STEP 7: MAIN PROGRAM
# -----------------------------
if __name__ == "__main__":
    raw_local = "raw_dataset_local"
    processed_local = "processed_dataset"

    #  Download raw dataset
    download_from_s3(BUCKET_NAME, RAW_PREFIX, raw_local)

    #  Process both splits
    for split in ["train", "validation"]:
        process_split(raw_local, processed_local, split)

    #  Ensure .keep files exist in labels folder (S3 visibility)
    os.makedirs(os.path.join(processed_local, "labels/train"), exist_ok=True)
    os.makedirs(os.path.join(processed_local, "labels/validation"), exist_ok=True)
    open(os.path.join(processed_local, "labels/train/.keep"), "w").close()
    open(os.path.join(processed_local, "labels/validation/.keep"), "w").close()

    #  Save classes list
    with open(os.path.join(processed_local, "classes.txt"), "w") as f:
        for cls in CLASSES:
            f.write(cls + "\n")

    #  Upload processed dataset to S3
    upload_to_s3(processed_local, BUCKET_NAME, PROCESSED_PREFIX)

    print(" Preprocessing completed successfully!")
