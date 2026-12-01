import io, base64
from PIL import Image

def _fake_heatmap():
    img = Image.new("RGB", (224, 224), (200, 60, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def predict(image):
    """Pretend model. Always returns the same made-up result."""
    return {
        "label": "AI-generated",
        "confidence": 0.91,
        "probabilities": {"real": 0.09, "ai_generated": 0.91},
        "heatmap_png_base64": _fake_heatmap(),
        "model_name": "DUMMY MODEL (not real)",
    }