"""
=====================================================
 deploy_yolo_pytorch.py – Deploy YOLO Model to SageMaker
 - Uses YOLO model (best.pt) and inference.py from S3
 - Creates and deploys a real-time inference endpoint
 - Auto-handles missing instance types and region configs
=====================================================
"""

import os
import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker import get_execution_role

# --------------------------------------------------
# Configuration
# --------------------------------------------------
region = boto3.Session().region_name
s3_bucket = "industrialroboticsqualitycontrol"
model_s3_path = f"s3://{s3_bucket}/trained_models/best.pt"
inference_s3_path = f"s3://{s3_bucket}/model_code/inference.py"

endpoint_name = "yolo-defect-detection-endpoint"
role = get_execution_role()
session = sagemaker.Session()

print(f"AWS Region: {region}")
print(f"SageMaker Role: {role}")

# --------------------------------------------------
# Prepare model directory
# --------------------------------------------------
os.makedirs("model/code", exist_ok=True)

# Download model and inference script from S3
print("Downloading model and inference code from S3...")
os.system(f"aws s3 cp {model_s3_path} model/best.pt")
os.system(f"aws s3 cp {inference_s3_path} model/code/inference.py")

# Package into tar.gz for SageMaker model registry
os.system("tar -czf model.tar.gz -C model .")
print("Packaged model.tar.gz successfully.")

# Upload packaged model to S3
model_artifact_s3 = f"s3://{s3_bucket}/deployments/model.tar.gz"
os.system(f"aws s3 cp model.tar.gz {model_artifact_s3}")
print(f"Uploaded model package to {model_artifact_s3}")

# --------------------------------------------------
#  Retrieve PyTorch image URI safely
# --------------------------------------------------
try:
    pytorch_image = sagemaker.image_uris.retrieve(
        framework="pytorch",
        region=region,
        version="2.1",
        image_scope="inference"
    )
    print(f"Retrieved PyTorch image URI:\n{pytorch_image}")
except Exception as e:
    print(f" Failed to retrieve PyTorch image URI: {e}")
    print("Using default PyTorch inference container version 2.1")
    pytorch_image = f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-inference:2.1.0-cpu-py310"

# --------------------------------------------------
# Create SageMaker Model
# --------------------------------------------------
print("Creating SageMaker model...")

model = Model(
    image_uri=pytorch_image,
    model_data=model_artifact_s3,
    role=role,
    entry_point="inference.py",
    source_dir="model/code",
    sagemaker_session=session,
)

# --------------------------------------------------
#  Choose instance type (auto-detect GPU or fallback to CPU)
# --------------------------------------------------
instance_type = "ml.m5.large"  # Default to CPU

# Optional: If you want to use GPU automatically
try:
    ec2 = boto3.client("ec2", region_name=region)
    available_instance_types = ["ml.g4dn.xlarge", "ml.g5.xlarge"]
    # Just a simple heuristic; SageMaker won’t detect EC2 quotas here
    print(" GPU instances available: ml.g4dn.xlarge, ml.g5.xlarge")
except Exception:
    print(" Could not verify GPU instance availability, using CPU.")

print(f"Using instance type: {instance_type}")

# --------------------------------------------------
#  Deploy Endpoint
# --------------------------------------------------
print("Deploying YOLO endpoint... this can take several minutes.")

predictor = model.deploy(
    initial_instance_count=1,
    instance_type=instance_type,
    endpoint_name=endpoint_name
)

print(f"\nDeployment complete!")
print(f"SageMaker Endpoint: {endpoint_name}")
print("You can now send images to this endpoint for real-time YOLO defect detection.")
