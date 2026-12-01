# ML Model (Vedant)

Pretrained ResNet18, fine-tuned to classify faces as Real / AI-generated / Inconclusive.

Use it:
    from ml.predictor import predict
    result = predict(path_or_file)

result has: label, confidence, probabilities, heatmap_png_base64, model_name.

Install: pip install -r ml/requirements.txt
Results: 95% accuracy on 2000 test images (see outputs/ and ML_NOTES.md).
Limitation: trained on older StyleGAN fakes, so it may miss newer AI generators.
Add a no-face check before calling predict().