"""Face-primary dual-branch prototype.

Primary branch:
    Face-trained ResNet50 feature extractor + SVM classifier.

Optional secondary branch:
    CASIA/general tampering ResNet50 feature extractor + SVM classifier.

If the CASIA model files are not present in Webapp/Models, the app still runs with
the face branch and ELA/noise forensic support.
"""

from flask import Flask, render_template, request, jsonify
import json
import os
from werkzeug.utils import secure_filename
from PIL import Image, ImageChops, ImageEnhance, ImageOps
import base64
import datetime
import numpy as np
import cv2
from io import BytesIO

import torch
import torch.nn as nn
from torchvision import models, transforms
import joblib


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Flask setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def load_oriented_rgb(image_source):
    """Apply EXIF orientation before returning a consistently oriented RGB image."""
    with Image.open(image_source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


# Hybrid model paths (Webapp/Models)
MODELS_DIR = os.path.join(BASE_DIR, "Models")          

# Final models produced by Final.ipynb.
FACE_FEATURE_EXTRACTOR_PATH = os.path.join(
    MODELS_DIR, "face_resnet50_feature_extractor_final.pth"
)
FACE_SVM_MODEL_PATH = os.path.join(
    MODELS_DIR, "face_resnet50_svm_classifier_final.pkl"
)
FACE_THRESHOLD_PATH = os.path.join(
    MODELS_DIR, "face_resnet50_svm_threshold_final.json"
)

GENERAL_FEATURE_EXTRACTOR_PATH = os.path.join(
    MODELS_DIR, "casia_resnet50_feature_extractor_final.pth"
)
GENERAL_SVM_MODEL_PATH = os.path.join(
    MODELS_DIR, "casia_resnet50_svm_classifier_final.pkl"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_face_threshold_metadata(path):
    """Load the calibrated probability threshold selected on validation data."""
    try:
        with open(path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)

        threshold = float(metadata["tampered_probability_threshold"])
        if not 0.0 < threshold < 1.0:
            raise ValueError("tampered_probability_threshold must be between 0 and 1")

        print(f"[OK] Loaded learned face threshold: {threshold:.2f} from {path}")
        return threshold, metadata
    except Exception as error:
        raise RuntimeError(
            f"Unable to load the learned face-model threshold from {path}: {error}"
        ) from error


FACE_DECISION_THRESHOLD, FACE_THRESHOLD_METADATA = load_face_threshold_metadata(
    FACE_THRESHOLD_PATH
)
FACE_MODEL_VERSION = FACE_THRESHOLD_METADATA.get("model_version", "unknown")


# Build feature extractor (ResNet50)
def build_feature_extractor():
    model = models.resnet50(weights=None)
    model.fc = nn.Identity()
    return model


# Load hybrid models once
def load_hybrid_branch(feature_path, svm_path, branch_name, required=False):
    try:
        if not os.path.exists(feature_path):
            if required:
                raise FileNotFoundError(f"{branch_name} feature extractor not found: {feature_path}")
            print(f"[WARN] Optional {branch_name} feature extractor not found: {feature_path}")
            return None, None

        if not os.path.exists(svm_path):
            if required:
                raise FileNotFoundError(f"{branch_name} SVM model not found: {svm_path}")
            print(f"[WARN] Optional {branch_name} SVM model not found: {svm_path}")
            return None, None

        extractor = build_feature_extractor().to(device)

        try:
            state_dict = torch.load(feature_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(feature_path, map_location=device)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        extractor.load_state_dict(state_dict, strict=True)
        extractor.eval()
        classifier = joblib.load(svm_path)

        print(f"[OK] Loaded {branch_name} feature extractor: {feature_path} on {device}")
        print(f"[OK] Loaded {branch_name} SVM classifier: {svm_path}")
        return extractor, classifier

    except Exception as e:
        print(f"[ERROR] {branch_name} branch load failed: {e}")
        if required:
            return None, None
        return None, None


face_feature_extractor, face_svm_classifier = load_hybrid_branch(
    FACE_FEATURE_EXTRACTOR_PATH,
    FACE_SVM_MODEL_PATH,
    "face",
    required=True
)

general_feature_extractor, general_svm_classifier = load_hybrid_branch(
    GENERAL_FEATURE_EXTRACTOR_PATH,
    GENERAL_SVM_MODEL_PATH,
    "general/CASIA",
    required=False
)


# Preprocess (Standard)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

CLASSES = ["Authentic", "Tampered"]

# Helpers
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


def pil_to_base64_png(image):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def normalize(img):
    """Helper from your ipynb to normalize min-max to 0-255"""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)


FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError(f"Failed to load face detector: {FACE_CASCADE_PATH}")


def detect_main_face(image, margin_ratio=0.25):
    """Return the largest face box with margin in original-image coordinates."""
    image_rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    if len(faces) == 0:
        return {"x": 0, "y": 0, "width": image.width, "height": image.height, "detected": False}

    x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
    margin = int(max(width, height) * margin_ratio)
    x1 = max(0, int(x - margin))
    y1 = max(0, int(y - margin))
    x2 = min(image.width, int(x + width + margin))
    y2 = min(image.height, int(y + height + margin))
    return {
        "x": x1,
        "y": y1,
        "width": x2 - x1,
        "height": y2 - y1,
        "detected": True,
    }


def validated_crop_box(image, form_data):
    """Use an adjusted browser crop when supplied; otherwise auto-detect the face."""
    keys = ("crop_x", "crop_y", "crop_width", "crop_height")
    if not all(form_data.get(key) not in (None, "") for key in keys):
        return detect_main_face(image)

    try:
        x = max(0, int(round(float(form_data["crop_x"]))))
        y = max(0, int(round(float(form_data["crop_y"]))))
        width = max(1, int(round(float(form_data["crop_width"]))))
        height = max(1, int(round(float(form_data["crop_height"]))))
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid face crop coordinates") from error

    x = min(x, image.width - 1)
    y = min(y, image.height - 1)
    width = min(width, image.width - x)
    height = min(height, image.height - y)
    return {"x": x, "y": y, "width": width, "height": height, "detected": True}


def crop_image(image, crop_box):
    x = crop_box["x"]
    y = crop_box["y"]
    return image.crop((x, y, x + crop_box["width"], y + crop_box["height"]))


# Forensics maps 
def generate_ela_image(image_path, quality=90, gamma=0.7):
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


def localized_face_suspicion_mask(fused_gray, noise_gray, face_box, max_regions=3):
    """Keep the strongest face-local forensic anomalies for the simple highlight view.

    This is an explanatory localisation heuristic, not a pixel-level segmentation model.
    It combines the fused ELA/noise response with local texture changes, restricts the
    result to the detected face, and removes small scattered components.
    """
    height, width = fused_gray.shape[:2]
    x1 = max(0, int(face_box["x"]))
    y1 = max(0, int(face_box["y"]))
    x2 = min(width, x1 + int(face_box["width"]))
    y2 = min(height, y1 + int(face_box["height"]))

    output = np.zeros((height, width), dtype=np.uint8)
    if x2 <= x1 or y2 <= y1:
        return output, 0

    fused_roi = fused_gray[y1:y2, x1:x2].astype(np.float32)
    noise_roi = noise_gray[y1:y2, x1:x2].astype(np.float32)

    # Unusually smooth or unusually noisy patches can both be informative.
    texture = cv2.GaussianBlur(noise_roi, (15, 15), 0)
    local_texture = cv2.GaussianBlur(texture, (51, 51), 0)
    texture_change = cv2.absdiff(texture, local_texture)

    fused_score = normalize(fused_roi).astype(np.float32)
    texture_score = normalize(texture_change).astype(np.float32)
    score = cv2.addWeighted(fused_score, 0.70, texture_score, 0.30, 0)
    score = cv2.GaussianBlur(score, (11, 11), 0)

    # Ignore corners of the rectangular crop and concentrate on the facial oval.
    face_oval = np.zeros(score.shape, dtype=np.uint8)
    center = (score.shape[1] // 2, score.shape[0] // 2)
    axes = (max(1, int(score.shape[1] * 0.44)), max(1, int(score.shape[0] * 0.48)))
    cv2.ellipse(face_oval, center, axes, 0, 0, 360, 255, -1)

    valid_scores = score[face_oval > 0]
    if valid_scores.size == 0:
        return output, 0

    threshold = float(np.percentile(valid_scores, 82))
    candidate = ((score >= threshold) & (face_oval > 0)).astype(np.uint8) * 255

    kernel_size = max(3, int(round(min(score.shape[:2]) * 0.025)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=2)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel, iterations=1)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    minimum_area = max(30, int(candidate.size * 0.004))
    components = [
        (index, int(stats[index, cv2.CC_STAT_AREA]))
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= minimum_area
    ]
    components.sort(key=lambda item: item[1], reverse=True)

    kept_roi = np.zeros_like(candidate)
    for component_index, _ in components[:max_regions]:
        kept_roi[labels == component_index] = 255

    output[y1:y2, x1:x2] = kept_roi
    return output, min(len(components), max_regions)


def create_suspicious_highlight(image_path, mask):
    """Draw clear, localised candidate regions for non-technical users."""
    original = cv2.imread(image_path)
    if original is None:
        raise ValueError("cv2 failed to read image")

    if mask.shape[:2] != original.shape[:2]:
        mask = cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)

    binary_mask = (mask > 0).astype(np.uint8) * 255
    highlighted = original.copy()
    highlight_layer = original.copy()
    highlight_layer[binary_mask > 0] = (0, 80, 255)
    highlighted = cv2.addWeighted(highlighted, 0.70, highlight_layer, 0.30, 0)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours:
        cv2.drawContours(highlighted, [contour], -1, (0, 215, 255), 3)
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(highlighted, (x, y), (x + width, y + height), (0, 80, 255), 2)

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


def evidence_strength(score, decision_point, high_margin=15.0):
    distance = abs(float(score) - float(decision_point))
    if distance >= high_margin:
        return "Strong"
    if distance >= high_margin / 2:
        return "Moderate"
    return "Weak"


def compute_final_status(face_tampered_prob, coverage_pct, general_tampered_prob=None):
    """Use the calibrated face-SVM threshold as the final model decision."""

    face_tampered_prob = float(face_tampered_prob)
    coverage_pct = float(coverage_pct)

    general_score = float(general_tampered_prob) if general_tampered_prob is not None else None
    threshold_percent = FACE_DECISION_THRESHOLD * 100.0
    label = "Tampered" if face_tampered_prob >= threshold_percent else "Authentic"

    return {
        "label": label,
        "emoji": "🔴" if label == "Tampered" else "🟢",
        "display_label": "Tampering Detected" if label == "Tampered" else "No Tampering Detected",
        "color": "#f15b4a" if label == "Tampered" else "#39c982",
        "score": round(face_tampered_prob, 2),
        "model_score": round(face_tampered_prob, 2),
        "ela_score": round(coverage_pct, 2),
        "threshold": round(threshold_percent, 2),
        "evidence_strength": evidence_strength(face_tampered_prob, threshold_percent),
        "face_evidence": f"{evidence_strength(face_tampered_prob, threshold_percent)} {label.lower()} evidence",
        "general_evidence": (
            f"{evidence_strength(general_score, 50.0)} "
            f"{'tampering' if general_score >= 50.0 else 'authentic'} evidence"
            if general_score is not None
            else "Unavailable"
        ),
        "ela_evidence": (
            "Strong inconsistency" if coverage_pct >= 35.0
            else "Moderate inconsistency" if coverage_pct >= 15.0
            else "Low inconsistency"
        ),
    }

# Explanation text
def describe_editing(label, tampered_prob, coverage_pct, mask, general_tampered_prob=None):
    model_is_tampered = label.lower() == "tampered"
    forensic_is_high = coverage_pct >= 50.0

    # Model = Authenthic , Forensic = Low
    if not model_is_tampered and not forensic_is_high:
        result = "Likely authentic; no strong forensic inconsistency."
    # Model = Authenthic , Forensic = High
    elif not model_is_tampered and forensic_is_high:
        result = "Model predicts authentic, but forensic analysis found high inconsistency."
    # Model = Tampered , Forensic = Low
    elif model_is_tampered and not forensic_is_high:
        result = "Likely tampered based mainly on the model prediction."
    # Model = Tampered , Forensic = High
    else:
        result = "Likely tampered, model and forensic evidence both indicate suspicious patterns."

    return (
        f"{result} "
        f"Tampered probability: {tampered_prob:.2f}%. "
        f"Forensic coverage: {coverage_pct:.2f}%."
    )


# Model prediction
def run_hybrid_branch(extractor, classifier, image, decision_threshold=0.5):
    if extractor is None or classifier is None:
        return None

    x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        features = extractor(x).detach().cpu().numpy()

    probs = classifier.predict_proba(features)[0]
    classes = list(classifier.classes_)
    authentic_index = classes.index(0)
    tampered_index = classes.index(1)

    tampered_probability = float(probs[tampered_index])
    authentic_probability = float(probs[authentic_index])
    pred_label = "Tampered" if tampered_probability >= decision_threshold else "Authentic"
    confidence = tampered_probability if pred_label == "Tampered" else authentic_probability

    return {
        "label": pred_label,
        "confidence": round(confidence * 100.0, 2),
        "tampered_prob": round(tampered_probability * 100.0, 2),
        "authentic_prob": round(authentic_probability * 100.0, 2),
        "decision_threshold": round(decision_threshold * 100.0, 2),
    }


def predict_tampering(original_image, face_image):
    face_prediction = run_hybrid_branch(
        face_feature_extractor,
        face_svm_classifier,
        face_image,
        FACE_DECISION_THRESHOLD,
    )
    if face_prediction is None:
        return None

    general_prediction = run_hybrid_branch(
        general_feature_extractor,
        general_svm_classifier,
        original_image,
        0.5,
    )

    return {
        "face": face_prediction,
        "general": general_prediction
    }


def main_suspicious_area(mask, face_box):
    suspicious_points = np.argwhere(mask > 0)
    if suspicious_points.size == 0:
        return "No concentrated region"

    centroid_y, centroid_x = suspicious_points.mean(axis=0)
    x = face_box["x"]
    y = face_box["y"]
    width = max(face_box["width"], 1)
    height = max(face_box["height"], 1)
    inside_face = x <= centroid_x <= x + width and y <= centroid_y <= y + height

    if not inside_face:
        return "Background or image-wide traces"

    relative_y = (centroid_y - y) / height
    relative_x = (centroid_x - x) / width
    if relative_y < 0.42:
        return "Upper face and eyes"
    if relative_y > 0.62:
        return "Lower face and mouth"
    if relative_x < 0.42:
        return "Left cheek area (viewer side)"
    if relative_x > 0.58:
        return "Right cheek area (viewer side)"
    return "Central face region"

# Routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect-face", methods=["POST"])
def detect_face_preview():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "Select an image first"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported image type"}), 400

    try:
        image = load_oriented_rgb(file.stream)
        face_box = detect_main_face(image)
        return jsonify({
            "crop": face_box,
            "image_width": image.width,
            "image_height": image.height,
        })
    except Exception as error:
        return jsonify({"error": f"Face preview failed: {error}"}), 400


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

    try:
        original_pil = load_oriented_rgb(filepath)
        # Store corrected pixels losslessly so file-based forensic functions
        # stay aligned without recompressing the original JPEG.
        analysis_filepath = os.path.splitext(filepath)[0] + "_oriented.png"
        original_pil.save(analysis_filepath, format="PNG")
        face_crop_box = validated_crop_box(original_pil, request.form)
        face_crop_pil = crop_image(original_pil, face_crop_box)
        face_crop_b64 = pil_to_base64_png(face_crop_pil)
    except Exception as error:
        return jsonify({"error": f"Failed to prepare face crop: {error}"}), 400

    # Forensics (Using new functions from your ipynb)
    try:
        ela_gray = generate_ela_image(analysis_filepath, quality=90, gamma=0.7)
        noise_gray = generate_noise_image(analysis_filepath)
        fused = hybrid_heatmap(ela_gray, noise_gray)
        overlay_bgr = overlay_heatmap_on_image(analysis_filepath, fused)
        coverage_pct, mask = suspicious_coverage_percent(fused)
        localized_mask, localized_region_count = localized_face_suspicion_mask(
            fused,
            noise_gray,
            face_crop_box,
        )
        highlight_bgr = create_suspicious_highlight(analysis_filepath, localized_mask)

        orig_bgr = cv2.imread(analysis_filepath, cv2.IMREAD_COLOR)

        orig_b64 = cv2_to_base64_png(orig_bgr)
        ela_b64 = cv2_to_base64_png(ela_gray)
        noise_b64 = cv2_to_base64_png(noise_gray)
        overlay_b64 = cv2_to_base64_png(overlay_bgr)
        highlight_b64 = cv2_to_base64_png(highlight_bgr)

    except Exception as e:
        return jsonify({"error": f"Failed to generate forensic maps: {e}"}), 500

    # Prediction
    prediction = predict_tampering(original_pil, face_crop_pil)
    if prediction is None:
        return jsonify({"error": "Face hybrid model not loaded. Check FACE_FEATURE_EXTRACTOR_PATH / FACE_SVM_MODEL_PATH / console logs."}), 500

    face_prediction = prediction["face"]
    general_prediction = prediction["general"]

    pred_label = face_prediction["label"]
    conf = face_prediction["confidence"]
    tampered_prob = face_prediction["tampered_prob"]
    authentic_prob = face_prediction["authentic_prob"]
    general_tampered_prob = general_prediction["tampered_prob"] if general_prediction else None

    # Final badge
    final_badge = compute_final_status(tampered_prob, coverage_pct, general_tampered_prob)

    suspicious_area = main_suspicious_area(localized_mask, face_crop_box)

    explanation = describe_editing(
        label=final_badge["label"],
        tampered_prob=tampered_prob,
        coverage_pct=coverage_pct,
        mask=mask,
        general_tampered_prob=general_tampered_prob
    )

    return jsonify({
        "filename": filename,
        "result": final_badge["label"].lower(),
        "confidence": conf,
        "tampered_prob": tampered_prob,
        "authentic_prob": authentic_prob,
        "face_prediction": face_prediction,
        "general_prediction": general_prediction,
        "general_branch_available": general_prediction is not None,
        "suspicious_coverage": coverage_pct,
        "final_status": final_badge["label"],
        "final_display_status": final_badge["display_label"],
        "final_color": final_badge["color"],
        "final_score": final_badge["score"],
        "final_model_score": final_badge["model_score"],
        "final_ela_score": final_badge["ela_score"],
        "decision_threshold": final_badge["threshold"],
        "evidence_strength": final_badge["evidence_strength"],
        "face_evidence": final_badge["face_evidence"],
        "general_evidence": final_badge["general_evidence"],
        "ela_evidence": final_badge["ela_evidence"],
        "main_suspicious_area": suspicious_area,
        "localized_region_count": localized_region_count,
        "model_version": FACE_MODEL_VERSION,
        "original_image": orig_b64,
        "face_crop_image": face_crop_b64,
        "face_crop": face_crop_box,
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
    app.run(debug=True, port=5001)
