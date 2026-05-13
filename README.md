# Image Tampering Detection

This project is a final year project prototype for detecting image tampering with a focus on face manipulation. It combines a machine learning model with classical image forensics so users can receive both a prediction and visual evidence.

## Overview

The application allows a user to upload an image and receive:

- A model prediction: `Authentic` or `Tampered`
- Authentic and tampered confidence scores
- Suspicious region coverage
- A visual suspicious-area highlight
- ELA and noise-based forensic views
- A downloadable analysis report

The current face-focused model pipeline uses:

```text
Image upload
-> ResNet50 feature extractor
-> SVM classifier
-> ELA + noise analysis
-> Final status and visual explanation
```

## Main Features

- Face-focused tampering detection
- Fine-tuned ResNet50 feature extraction
- SVM-based classification
- Error Level Analysis (ELA)
- Noise residual analysis
- Suspicious-area highlight image
- Original vs highlighted image comparison
- Confidence bars for model prediction and suspicious coverage
- Zoom controls and mouse-wheel zoom for image inspection
- PDF report export

## Project Structure

```text
Code/
|-- ImageTamperingProject/
|   |-- ImageTamperingProject.ipynb
|   |-- ImageTamperingProjectV2.ipynb
|   |-- datasets/              # Ignored by Git
|   |-- output/                # Ignored by Git
|   `-- utils/
|
|-- Webapp/
|   |-- app.py                 # ResNet50 direct prediction version
|   |-- app2.py                # Hybrid ResNet50 feature extractor + SVM version
|   |-- Models/
|   |   |-- face_finetuned_model_20000.pth
|   |   |-- face_resnet50_feature_extractor.pth
|   |   `-- face_resnet50_svm_classifier.pkl
|   |-- Static/
|   |-- templates/
|   |   |-- base.html
|   |   |-- index.html
|   |   `-- aboutUs.html
|   `-- uploads/              # Ignored by Git
|
`-- README.md
```

## Recommended App Version

Use `app2.py` for the latest hybrid model:

```powershell
cd C:\MMU\Year3_Sem1\FYP\FYP1\Code
python Webapp\app2.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Installation

Install the required Python packages:

```powershell
pip install flask pillow numpy opencv-python torch torchvision scikit-learn joblib
```

The SVM model was saved with `scikit-learn 1.6.1`, so this version is recommended:

```powershell
pip install scikit-learn==1.6.1
```

## Model Pipeline

The hybrid model uses ResNet50 as a deep feature extractor and SVM as the final classifier.

1. The uploaded image is resized to `224 x 224`.
2. The image is normalized using ImageNet mean and standard deviation.
3. ResNet50 extracts a 2048-dimensional feature vector.
4. The SVM classifier predicts whether the image is authentic or tampered.
5. ELA and noise analysis generate forensic maps.
6. A suspicious mask is generated from the combined forensic map.
7. The app creates a highlighted image showing suspicious regions.

## Suspicious Highlight Explanation

The suspicious highlight does not prove tampering by itself. It shows areas with unusual compression or noise patterns.

Possible causes include:

- Face manipulation
- Image splicing
- Object or background editing
- JPEG recompression
- Resizing
- Screenshot artifacts
- Filters or sharpening

The final status combines model prediction and forensic evidence.

## Important Limitation

This project is focused mainly on face tampering. If an edit happens outside the face region, such as clothing or background manipulation, the model may not classify it as tampered. In such cases, the forensic highlight may still show suspicious traces and the final result may become inconclusive.

## Dataset Notes

The datasets and generated output folders are ignored by Git because they are large.

Ignored folders include:

```text
ImageTamperingProject/datasets/
ImageTamperingProject/output/
Webapp/uploads/
```

## GitHub Notes

Some model files are large. GitHub may warn when files are larger than 50 MB. If future model files exceed 100 MB, use Git LFS or store the model files separately.

## Disclaimer

This application is a research prototype. The result should be treated as supportive evidence, not final proof of tampering. Compression, resizing, screenshots, lighting, and image filters can affect forensic signals.
