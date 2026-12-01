import os, io, base64
import numpy as np
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "deepfake_resnet18.pth")
CLASS_NAMES = ["fake", "real"]     # same order as training: fake=0, real=1
THRESHOLD = 0.80                   # cutoff 
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# The model loads once, when this file is first used
_model = models.resnet18(weights=None)
_model.fc = nn.Linear(_model.fc.in_features, 2)
_model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
_model.eval()
_cam = GradCAM(model=_model, target_layers=[_model.layer4[-1]])


def predict(image):
    """image = a file path or an open file. Returns the agreed dictionary."""
    img = Image.open(image).convert("RGB")
    x = _tfm(img).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(_model(x), 1)[0]
    idx = int(probs.argmax())
    conf = float(probs[idx])

    if conf < THRESHOLD:
        label = "Inconclusive"
    elif CLASS_NAMES[idx] == "real":
        label = "Real"
    else:
        label = "AI-generated"

    grayscale = _cam(input_tensor=x, targets=None)[0]
    rgb = np.array(img.resize((224, 224))).astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb, grayscale, use_rgb=True)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    heat = base64.b64encode(buf.getvalue()).decode()

    return {
        "label": label,
        "confidence": round(conf, 4),
        "probabilities": {
            "real": round(float(probs[CLASS_NAMES.index("real")]), 4),
            "ai_generated": round(float(probs[CLASS_NAMES.index("fake")]), 4),
        },
        "heatmap_png_base64": heat,
        "model_name": "ResNet18 (Real vs AI faces)",
    }