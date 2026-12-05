# Indian Sign Language (ISL) Recognition with Deep Learning
[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/Blaze937/sign_language_recognition)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Python](https://img.shields.io/badge/Python-3.11+-blue)

> **Note:** Please find the model weights on [Hugging Face](https://huggingface.co/spaces/Blaze937/sign_language_recognition).

An end-to-end computer vision pipeline for classifying **35 Indian Sign Language (ISL) gestures** (`1–9` and `A–Z`) from grayscale hand images, deployed as a real-time interactive web app on Hugging Face Spaces.

🔗 **Try the Live Demo:** [huggingface.co/spaces/Blaze937/sign_language_recognition](https://huggingface.co/spaces/Blaze937/sign_language_recognition)

---

## 🛠️ Engineering Highlights & Leakage Prevention

Most sign language datasets contain bursts of near-identical video frames that cause standard random splits to leak across train and test sets. To ensure genuine generalization:

1. **Perceptual Deduplication (`16×16` Average Hash):** Filtered out **25,790** near-duplicate frames from the raw 42,745-image dataset, retaining **16,955** unique samples.
2. **Leak-Free Grouped Splitting (`StratifiedGroupKFold`):** Grouped consecutive session frames together before splitting (`80% Train` / `10% Val` / `10% Test` = `13,578` / `1,690` / `1,687` images) so no recording session overlaps across splits.
3. **Domain-Specific Augmentation:** Applied realistic sign-language augmentations (`±8%` rotation, `±15%` zoom, `±10%` translation, contrast/brightness shifts, Gaussian sensor noise, and random photo inversion) while deliberately avoiding vertical flips that would alter gesture semantics.
4. **Mobile Inference Alignment:** Added automatic EXIF orientation correction and square center-cropping so phone camera uploads and webcam snapshots match the `64×64` grayscale training distribution.

---

## 🏗️ Model Architecture

A custom lightweight **6-layer 2D Convolutional Neural Network (CNN)** trained on `64×64×1` grayscale inputs:
* **Feature Extractor:** `Conv2D(24)` + `BatchNorm` → `Conv2D(64)` → `Conv2D(64)` → `Conv2D(128) × 2` → `Conv2D(256)` with `MaxPooling2D` and `Dropout(0.3)` regularization.
* **Classifier Head:** `Flatten` → `Dense(2352, ReLU)` → `Dropout(0.5)` → `Dense(35, Softmax)`.

---

## 📊 Evaluation & Stress-Test Results

Evaluated on the held-out grouped test set (`1,687` images across all 35 classes):

| Condition | Test Accuracy | Test Loss |
| :--- | :---: | :---: |
| **Clean Test Set** | **100.00%** | **0.0032** |
| Random Rotation (`±15°`) | 100.00% | 0.0030 |
| Random Rotation (`±30°`) | 99.82% | 0.0070 |
| Brightness Shift (`±20%`) | 100.00% | 0.0038 |
| Gaussian Noise (`σ = 0.05`) | 100.00% | 0.0047 |
| Random Zoom (`±25%`) | 99.82% | 0.0145 |
| **Combined Webcam Stress Test** *(Brightness + Noise + Zoom)* | **99.88%** | **0.0120** |

---

## 📂 Repository & Deployment Structure

* **GitHub (`indian-sign-language-with-deep-learning.ipynb`):** Full data cleaning, deduplication, grouped splitting, CNN training, classification report, confusion matrix, and perturbation stress tests.
* **Hugging Face Space ([`Blaze937/sign_language_recognition`](https://huggingface.co/spaces/Blaze937/sign_language_recognition)):** Hosts `Prediction_Model.keras`, `class_names.json`, and the Gradio inference app (`app.py`).
