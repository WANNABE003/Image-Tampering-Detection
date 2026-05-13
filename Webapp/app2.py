from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from PIL import Image, ImageChops, ImageEnhance
import base64
import datetime
import numpy as np
import cv2
from io import BytesIO

import torch
import torch.nn as nn
from torchvision import models, transforms
import joblib


# =========================
# Flask setup
# =========================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('Webapp', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


# =========================
# Hybrid model paths (Webapp/Models)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../Webapp
MODELS_DIR = os.path.join(BASE_DIR, "Models")           # .../Webapp/Models

FEATURE_EXTRACTOR_PATH = os.path.join(MODELS_DIR, "face_resnet50_feature_extractor.pth")
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "face_resnet50_svm_classifier.pkl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Build feature extractor (ResNet50)
# =========================
def build_feature_extractor():
    model = models.resnet50(weights=None)
    model.fc = nn.Identity()
    return model


# =========================
# Load hybrid model once
# =========================
feature_extractor = None
svm_classifier = None
try:
    if not os.path.exists(FEATURE_EXTRACTOR_PATH):
        raise FileNotFoundError(f"Feature extractor file not found: {FEATURE_EXTRACTOR_PATH}")
    if not os.path.exists(SVM_MODEL_PATH):
        raise FileNotFoundError(f"SVM model file not found: {SVM_MODEL_PATH}")

    feature_extractor = build_feature_extractor().to(device)

    try:
        state_dict = torch.load(FEATURE_EXTRACTOR_PATH, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(FEATURE_EXTRACTOR_PATH, map_location=device)

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    feature_extractor.load_state_dict(state_dict, strict=True)
    feature_extractor.eval()
    print(f"[OK] Loaded feature extractor: {FEATURE_EXTRACTOR_PATH} on {device}")

    svm_classifier = joblib.load(SVM_MODEL_PATH)
    print(f"[OK] Loaded SVM classifier: {SVM_MODEL_PATH}")

except Exception as e:
    print(f"[ERROR] Hybrid model load failed: {e}")
    feature_extractor = None
    svm_classifier = None


# =========================
# Preprocess (Standard)
# =========================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

CLASSES = ["Authentic", "Tampered"]


# =========================
# Helpers
# =========================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def cv2_to_base64_png(img):
    if img is None:
        return None
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def normalize(img):
    """Helper from your ipynb to normalize min-max to 0-255"""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


# =========================
# Forensics maps (UPDATED TO MATCH IPYNB)
# =========================
def generate_ela_image(image_path, quality=90, gamma=0.3):
    """
    Generates ELA using BytesIO buffer and Gamma correction 
    to control intensity, exactly as per your snippet.
    """
    original = Image.open(image_path).convert('RGB')

    # Use memory buffer instead of temp file
    buffer = BytesIO()
    original.save(buffer, 'JPEG', quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer)

    ela = ImageChops.difference(original, compressed)

    # Scale by max difference
    extrema = ela.getextrema()
    max_diff = max([ex[1] for ex in extrema]) or 1
    scale = 255.0 / max_diff
    ela = ImageEnhance.Brightness(ela).enhance(scale)
    
    # Convert to float for Gamma correction
    ela = np.array(ela.convert("L")).astype(np.float32) / 255.0
    
    # Apply Gamma to make white 'pop' (intensity scaling)
    ela = np.power(ela, gamma)
    
    return (ela * 255).astype(np.uint8)


def generate_noise_image(image_path):
    """Simple noise analysis using difference from median/gaussian filter"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("cv2 failed to read image")
        
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    noise = cv2.absdiff(img, blur)
    return noise


def hybrid_heatmap(ela, noise, alpha=0.6):
    """Fuses normalized ELA and Noise maps"""
    ela_n = normalize(ela)
    noise_n = normalize(noise)
    fused = cv2.addWeighted(ela_n, alpha, noise_n, 1 - alpha, 0)
    return fused


def overlay_heatmap_on_image(image_path, heatmap):
    """Overlays heatmap using JET colormap with 0.6/0.4 weights"""
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError("cv2 failed to read image")
        
    heatmap_color = cv2.applyColorMap(heatmap.astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original, 0.6, heatmap_color, 0.4, 0)
    return overlay


def create_suspicious_highlight(image_path, mask):
    """Creates a simple red/yellow suspicious-region highlight for non-technical users."""
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError("cv2 failed to read image")

    if mask.shape[:2] != original.shape[:2]:
        mask = cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)

    binary_mask = (mask > 0).astype(np.uint8) * 255
    highlight_layer = np.zeros_like(original)
    highlight_layer[binary_mask > 0] = (0, 185, 255)

    highlighted = cv2.addWeighted(original, 0.88, highlight_layer, 0.25, 0)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(highlighted, contours, -1, (0, 140, 255), 1)

    return highlighted


def suspicious_coverage_percent(fused_gray):
    """
    Calculates percentage of suspicious pixels.
    Uses Otsu thresholding on the fused map.
    """
    blur = cv2.GaussianBlur(fused_gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    pct = 100.0 * (mask > 0).sum() / mask.size
    return round(float(pct), 2), mask


def compute_final_status(tampered_prob, coverage_pct):
    authentic_prob = 100.0 - float(tampered_prob)

    if tampered_prob > 70.0:
        return {"label": "Likely Tampered", "emoji": "🔴", "color": "#e74c3c"}

    if authentic_prob > 70.0:
        if coverage_pct < 10.0:
            return {"label": "Likely Authentic", "emoji": "🟢", "color": "#2ecc71"}
        if coverage_pct > 30.0:
            return {"label": "Inconclusive", "emoji": "🟡", "color": "#f1c40f"}

    return {"label": "Inconclusive", "emoji": "🟡", "color": "#f1c40f"}


# =========================
# Explanation text
# =========================
def describe_editing(label, tampered_prob, coverage_pct, mask):
    global_like = coverage_pct >= 20.0

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    regions = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([])
    big_blob = (regions.max() / mask.size) if regions.size else 0.0
    localized_like = (coverage_pct < 20.0) and (big_blob > 0.02)

    notes = []
    notes.append(f"Model predicts {label} (tampered probability: {tampered_prob:.2f}%).")
    notes.append(f"Heatmap flags {coverage_pct:.2f}% of pixels as suspicious.")

    if global_like:
        notes.append(
            "The suspicious pattern appears across most of the image. This often happens when the image has been re-saved (JPEG compression), resized, or sharpened."
        )
    elif localized_like:
        notes.append(
            "The suspicious pattern is mainly in one area. This can happen when a part of the image was edited (e.g., face swap, object removal)."
        )
    else:
        notes.append(
            "The suspicious pattern appears in multiple areas. This can be caused by image texture/noise or light post-processing."
        )

    if (label.lower() == "authentic") and (coverage_pct > 20.0):
        notes.append(
            "Because the model still predicts authentic, this strong heatmap is likely caused by compression rather than malicious tampering."
        )

    return " ".join(notes)


# =========================
# Model prediction
# =========================
def predict_tampering(image_path):
    if feature_extractor is None or svm_classifier is None:
        return None, None, None, None

    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = feature_extractor(x).detach().cpu().numpy()

    probs = svm_classifier.predict_proba(features)[0]

    pred_idx = int(np.argmax(probs))
    pred_label = CLASSES[pred_idx]

    tampered_prob = float(probs[1] * 100.0)
    authentic_prob = float(probs[0] * 100.0)
    confidence = float(probs[pred_idx] * 100.0)

    return pred_label, round(confidence, 2), round(tampered_prob, 2), round(authentic_prob, 2)


# =========================
# Routes
# =========================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not (file and allowed_file(file.filename)):
        return jsonify({"error": "Invalid file type"}), 400

    today = datetime.datetime.now().strftime("%d%m%y")
    today_folder = os.path.join(app.config["UPLOAD_FOLDER"], today)
    os.makedirs(today_folder, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%H%M%S")
    original_name = secure_filename(file.filename)
    filename = f"{timestamp}_{original_name}"
    filepath = os.path.join(today_folder, filename)
    file.save(filepath)

    # Forensics (Using new functions from your ipynb)
    try:
        ela_gray = generate_ela_image(filepath, quality=90, gamma=0.3)
        noise_gray = generate_noise_image(filepath)
        fused = hybrid_heatmap(ela_gray, noise_gray)
        overlay_bgr = overlay_heatmap_on_image(filepath, fused)
        coverage_pct, mask = suspicious_coverage_percent(fused)
        highlight_bgr = create_suspicious_highlight(filepath, mask)

        orig_bgr = cv2.imread(filepath, cv2.IMREAD_COLOR)

        orig_b64 = cv2_to_base64_png(orig_bgr)
        ela_b64 = cv2_to_base64_png(ela_gray)
        noise_b64 = cv2_to_base64_png(noise_gray)
        overlay_b64 = cv2_to_base64_png(overlay_bgr)
        highlight_b64 = cv2_to_base64_png(highlight_bgr)

    except Exception as e:
        return jsonify({"error": f"Failed to generate forensic maps: {e}"}), 500

    # Prediction
    pred_label, conf, tampered_prob, authentic_prob = predict_tampering(filepath)
    if pred_label is None:
        return jsonify({"error": "Hybrid model not loaded. Check FEATURE_EXTRACTOR_PATH / SVM_MODEL_PATH / console logs."}), 500

    # Final badge
    final_badge = compute_final_status(tampered_prob, coverage_pct)

    explanation = describe_editing(
        label=pred_label,
        tampered_prob=tampered_prob,
        coverage_pct=coverage_pct,
        mask=mask
    )

    return jsonify({
        "filename": filename,
        "result": pred_label.lower(),
        "confidence": conf,
        "tampered_prob": tampered_prob,
        "authentic_prob": authentic_prob,
        "suspicious_coverage": coverage_pct,
        "final_status": final_badge["label"],
        "final_emoji": final_badge["emoji"],
        "final_color": final_badge["color"],
        "original_image": orig_b64,
        "ela_image": ela_b64,
        "noise_image": noise_b64,
        "overlay_image": overlay_b64,
        "highlight_image": highlight_b64,
        "explanation": explanation,
        "message": f"Saved in {today_folder}"
    }), 200


@app.route("/about")
def about():
    return render_template("aboutUs.html")

if __name__ == "__main__":
    app.run(debug=True)
