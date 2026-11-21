from pathlib import Path
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
CUSTOM_MODEL = ROOT / "models" / "best.pt"
DEFAULT_MODEL = "yolov8n.pt"

st.set_page_config(page_title="Tesla Object Detection", page_icon="🚘", layout="wide")
st.title("🚘 Tesla Object Detection")
st.write("Upload an image to detect Tesla vehicles with a YOLOv8 model.")

@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)

if CUSTOM_MODEL.exists():
    model_path = str(CUSTOM_MODEL)
    st.success("Tesla-specific model loaded: models/best.pt")
else:
    model_path = DEFAULT_MODEL
    st.warning(
        "Tesla-specific weights were not found. The app is using the standard "
        "YOLOv8n COCO model, which can detect general cars but cannot reliably "
        "identify Tesla as a brand. Train a custom model and save it as "
        "models/best.pt to enable Tesla-specific detection."
    )

conf = st.slider("Confidence threshold", min_value=0.10, max_value=0.95, value=0.35, step=0.05)
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original image")
        st.image(image, use_container_width=True)

    try:
        model = load_model(model_path)
        results = model.predict(source=image, conf=conf, verbose=False)
        result = results[0]
        annotated = result.plot()  # BGR numpy array
        annotated_rgb = annotated[:, :, ::-1]

        with col2:
            st.subheader("Detection result")
            st.image(annotated_rgb, use_container_width=True)

        names = result.names
        boxes = result.boxes
        detections = []
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                score = float(box.conf.item())
                xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                detections.append({
                    "Detected class": names.get(cls_id, str(cls_id)),
                    "Confidence (%)": round(score * 100, 2),
                    "Bounding box (x1, y1, x2, y2)": str(xyxy)
                })

        st.subheader("Prediction summary")
        st.metric("Objects detected", len(detections))

        if detections:
            st.dataframe(detections, use_container_width=True, hide_index=True)
        else:
            st.info("No objects were detected above the selected confidence threshold.")

        # Save and offer the annotated image as a download.
        from PIL import Image as PILImage
        import io
        output_image = PILImage.fromarray(annotated_rgb)
        buffer = io.BytesIO()
        output_image.save(buffer, format="PNG")
        st.download_button(
            "Download detected image",
            data=buffer.getvalue(),
            file_name="tesla_detection_result.png",
            mime="image/png"
        )
    except Exception as exc:
        st.error(f"Detection failed: {exc}")
        st.exception(exc)
else:
    st.info("Upload a photo to start detection.")
