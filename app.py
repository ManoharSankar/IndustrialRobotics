"""
Streamlit Dashboard – Industrial Defect Detection (Single File)
Includes:
- AWS SNS alerts for severe defects
- CloudWatch metrics
- YOLO bounding box visualization
"""

import streamlit as st
import boto3
import json
import base64
from PIL import Image, ImageDraw, ImageFont
import io
from datetime import datetime

# -----------------------------
# Configuration
# -----------------------------
ENDPOINT_NAME = "yolo-defect-detection-endpoint"
SNS_TOPIC_ARN = "arn:aws:sns:ap-south-1:051826708114:defect_alerts"  # replace with your SNS ARN
CLOUDWATCH_NAMESPACE = "IndustrialQualityMonitoring"
AWS_REGION = "ap-south-1"  # Replace with your AWS region

# -----------------------------
# AWS Clients
# -----------------------------
runtime = boto3.client("sagemaker-runtime", region_name=AWS_REGION)
sns = boto3.client("sns", region_name=AWS_REGION)
cloudwatch = boto3.client("cloudwatch", region_name=AWS_REGION)

# -----------------------------
# Helper Functions
# -----------------------------
def send_sns_alert(topic_arn, result):
    """Send SNS alert for severe defects."""
    message = {
        "timestamp": str(datetime.utcnow()),
        "alert": "Severe defect detected!",
        "details": result
    }
    sns.publish(
        TopicArn=topic_arn,
        Subject="🚨 Defect Alert - Manufacturing Line",
        Message=json.dumps(message, indent=2)
    )
    print("✅ SNS alert sent successfully.")

def put_cloudwatch_metric(namespace, metric_name, value):
    """Publish custom metric to CloudWatch."""
    cloudwatch.put_metric_data(
        Namespace=namespace,
        MetricData=[{
            "MetricName": metric_name,
            "Value": value,
            "Unit": "Count",
            "Timestamp": datetime.utcnow()
        }]
    )
    print(f"✅ CloudWatch metric '{metric_name}' recorded: {value}")

def draw_boxes(image, defects):
    """Draw bounding boxes on image."""
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for defect in defects:
        bbox = defect.get("bbox", None)  # expected format [x1, y1, x2, y2]
        cls = defect.get("class", "")
        conf = defect.get("confidence", 0)
        if bbox:
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, y1-10), f"{cls} {conf:.2f}", fill="red", font=font)
    return image

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Defect Detection Dashboard", layout="wide")
st.title("🏭 Industrial Defect Detection Dashboard")
st.markdown("Detect and monitor surface defects in real-time.")

uploaded_image = st.file_uploader("📤 Upload an image for inspection", type=["jpg", "png", "jpeg"])

if uploaded_image:
    st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)

    # Convert image to Base64 for SageMaker
    img_bytes = uploaded_image.read()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    payload = json.dumps({"image": img_b64})

    with st.spinner("Analyzing for defects..."):
        try:
            response = runtime.invoke_endpoint(
                EndpointName=ENDPOINT_NAME,
                ContentType="application/json",
                Body=payload
            )
            result = json.loads(response["Body"].read().decode())
        except Exception as e:
            st.error(f"❌ Error invoking endpoint: {e}")
            st.stop()

    st.subheader("🧠 Model Predictions")
    st.json(result)

    defects = result.get("defects", [])
    num_defects = len(defects)
    st.metric(label="Detected Defects", value=num_defects)

    # Push metrics to CloudWatch
    put_cloudwatch_metric(CLOUDWATCH_NAMESPACE, "DetectedDefects", num_defects)

    # Draw bounding boxes on image
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    image_with_boxes = draw_boxes(image, defects)
    st.subheader("📸 Detected Defects Image")
    st.image(image_with_boxes, use_container_width=True)

    # Trigger alerts for severe defects
    severe_classes = {"cr", "crack", "inclusion", "hole"}
    found_severe = any(d["class"].lower() in severe_classes for d in defects)

    if found_severe:
        send_sns_alert(SNS_TOPIC_ARN, result)
        st.error("🚨 Severe defect detected! Alert sent to quality team.")
    elif num_defects > 0:
        st.warning("⚠️ Minor defects detected — review recommended.")
    else:
        st.success("✅ No defects detected.")

st.markdown("---")
st.caption("Powered by YOLOv8 + AWS SageMaker + Streamlit")