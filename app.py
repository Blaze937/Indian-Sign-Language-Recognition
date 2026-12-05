import json
import numpy as np
import tensorflow as tf
import gradio as gr
import spaces
from PIL import Image, ImageOps

model = tf.keras.models.load_model("Prediction_Model.keras")

with open("class_names.json", "r") as f:
    class_names = json.load(f)

IMG_SIZE = (64, 64)

# Warm up Keras graph at startup so the first user click is instant
_ = model(np.zeros((1, 64, 64, 1), dtype=np.float32), training=False)


# Satisfies ZeroGPU's startup check without triggering a 45s GPU cold-start on every click
@spaces.GPU
def _zero_gpu_placeholder():
    pass


def predict_sign(image: Image.Image):
    if image is None:
        return {}

    # Fix phone EXIF rotation & center-crop to square
    image = ImageOps.exif_transpose(image)
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    cropped = image.crop((left, top, left + side, top + side))

    # Grayscale -> 64x64 -> [0, 1]
    gray = cropped.convert("L").resize(IMG_SIZE, Image.Resampling.LANCZOS)
    img_array = np.asarray(gray, dtype=np.float32) / 255.0
    model_input = np.expand_dims(img_array, axis=(0, -1))

    # Direct forward pass is much faster than model.predict() for single images
    probs = model(model_input, training=False).numpy()[0]
    return {class_names[i]: float(probs[i]) for i in range(len(class_names))}


demo = gr.Interface(
    fn=predict_sign,
    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        label="Upload or Capture an ISL Hand Sign",
    ),
    outputs=gr.Label(
        num_top_classes=3,
        label="Top-3 Predicted Signs",
    ),
    title="Indian Sign Language (ISL) Recognition",
    description="Upload a hand sign image or use your webcam to classify Indian Sign Language gestures (1–9, A–Z).",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()