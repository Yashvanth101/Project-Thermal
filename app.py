import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from PIL import Image
import numpy as np
from dotenv import load_dotenv
import google.generativeai as genai

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ Gemini API key not found. Please set GEMINI_API_KEY in your .env file.")

genai.configure(api_key=GEMINI_API_KEY)

# -------------------------------
# Config
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = r"E:\projectThermal\projectThermal\KRISHNAKUMAR_finetuned.pth"
YOLO_MODEL_PATH = r"E:\projectThermal\projectThermal\yolo11n.pt"
NUM_CLASSES = 6
CLASS_NAMES = ['Iron', 'Vitamin_A', 'Vitamin_B12', 'Vitamin_C', 'Vitamin_D', 'healthy']

# -------------------------------
# Load YOLOv11 (face detection)
# -------------------------------
yolo = YOLO(YOLO_MODEL_PATH)

# -------------------------------
# Load EfficientNetB4 classifier
# -------------------------------
def load_classifier():
    model = models.efficientnet_b4(weights=None)

    # Adapt first conv to grayscale
    old_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(
        1, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )
    with torch.no_grad():
        model.features[0][0].weight = nn.Parameter(
            old_conv.weight.mean(dim=1, keepdim=True)
        )

    # Update classifier head
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    # Load checkpoint
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        print("🔄 Loading model from checkpoint...")
        state_dict = checkpoint["model_state_dict"]
    else:
        print("🔄 Loading model from pure weights...")
        state_dict = checkpoint

    # Allow non-strict loading (e.g., if classifier layer differs)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"⚠️ Missing keys in checkpoint: {missing}")
    if unexpected:
        print(f"⚠️ Unexpected keys in checkpoint: {unexpected}")

    model = model.to(DEVICE)
    model.eval()
    return model

classifier = load_classifier()

# -------------------------------
# Preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# -------------------------------
# Thermal conversion (stub)
# -------------------------------
def to_thermal_with_gemini(img_pil):
    """
    Simulate thermal using OpenCV colormap.
    Replace with Gemini multimodal API if needed.
    """
    img_cv = np.array(img_pil)
    img_gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
    img_thermal = cv2.applyColorMap(img_gray, cv2.COLORMAP_JET)
    return Image.fromarray(cv2.cvtColor(img_thermal, cv2.COLOR_BGR2RGB))

# -------------------------------
# Remedy generator
# -------------------------------
def get_remedy_from_llm(label):
    if label == "healthy":
        return "✅ No remedy needed, person is healthy."
    else:
        prompt = f"The AI detected {label}. Suggest a simple medical or lifestyle remedy."
        response = genai.GenerativeModel("gemini-1.5-flash").generate_content(prompt)
        return response.text

# -------------------------------
# Process single image
# -------------------------------
def process_image(image_path):
    # Load image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"❌ Could not read image: {image_path}")
        return

    # Detect face(s) with YOLO
    results = yolo(frame)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # Convert face to PIL
            face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

            # Convert to thermal (simulated)
            thermal_face = to_thermal_with_gemini(face_pil)

            # Preprocess
            input_tensor = transform(thermal_face).unsqueeze(0).to(DEVICE)

            # Predict
            with torch.no_grad():
                outputs = classifier(input_tensor)
                pred = outputs.argmax(1).item()

            label = CLASS_NAMES[pred]
            remedy = get_remedy_from_llm(label)

            print(f"\n🧾 Prediction: {label}")
            print(f"💊 Remedy: {remedy}\n")
            return  # only process first detected face

# -------------------------------
# Run
# -------------------------------
if __name__ == "__main__":
    test_image = r"E:\projectThermal\projectThermal\unnamed.png"  # change path here
    process_image(test_image)
