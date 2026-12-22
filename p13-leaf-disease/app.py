"""Hugging Face Spaces demo (the brief's stretch goal): upload a tomato-leaf photo, get a diagnosis.

To deploy: create a Gradio Space, upload app.py, the leafdx/ folder, best_model.pt
(python predict.py --runs runs --export best_model.pt) and a requirements.txt with
torch, torchvision, timm, safetensors, pillow, numpy, gradio. Locally: pip install gradio; python app.py
"""
from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
from PIL import ImageOps

from leafdx.engine import predict
from predict import load_model

MODEL = Path(__file__).with_name("best_model.pt")
net, classes, size = load_model(MODEL)

NOTE = ("Trained on PlantVillage (single leaves photographed on a plain background). It is far less reliable on "
        "photos taken in a field: photograph one leaf, filling most of the frame, on a plain background. "
        "A screening aid, not an agronomist.")


def diagnose(img):
    if img is None:
        return {}
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(256, round(w * s)), max(256, round(h * s))))
    w, h = img.size
    l, t = (w - 256) // 2, (h - 256) // 2
    arr = np.asarray(img.crop((l, t, l + 256, t + 256)), dtype=np.uint8)[None]
    p = predict(net, arr, size, tta=True)[0]
    return {classes[i].replace("_", " "): float(p[i]) for i in np.argsort(-p)[:5]}


demo = gr.Interface(fn=diagnose, inputs=gr.Image(type="pil", label="tomato leaf photo"),
                    outputs=gr.Label(num_top_classes=3, label="diagnosis"),
                    title="Tomato leaf disease screening", description=NOTE)

if __name__ == "__main__":
    demo.launch()
