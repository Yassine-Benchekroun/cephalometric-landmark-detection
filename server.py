"""
DentaVision web server.

Serves the presentation site in web/ and exposes the landmark model:
    GET  /api/health   -> {"model_loaded": bool, "detail": str | None}
    POST /api/analyse  -> {"width", "height", "landmarks": [[x, y] * 19], "steiner": {...}}

Run:
    python server.py            (then open http://127.0.0.1:8000)

Without model_weights.pth the site still works in demo mode.
"""
import io
import os

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

import diagnostic_math

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.environ.get("DENTAVISION_WEIGHTS", os.path.join(ROOT, "model_weights.pth"))
MODEL_INPUT = 512
MAX_UPLOAD_BYTES = 40 * 1024 * 1024

app = FastAPI(title="DentaVision")
_state = {"model": None, "error": None, "tried": False}


def get_model():
    """Loads EfficientNet-B4 + weights once. torch is imported lazily so demo mode needs no torch."""
    if not _state["tried"]:
        _state["tried"] = True
        if not os.path.exists(WEIGHTS_PATH):
            _state["error"] = f"{os.path.basename(WEIGHTS_PATH)} not found"
        else:
            try:
                import torch
                import model_trainer

                model = model_trainer.build_model()
                model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
                model.eval()
                _state["model"] = model
            except Exception as exc:  # noqa: BLE001 - report any load failure as "not loaded"
                _state["error"] = f"could not load weights ({type(exc).__name__}: {exc})"
    return _state["model"]


def predict(model, img_512):
    """Returns 38 normalised coordinates in [0, 1] for a uint8 RGB 512x512 array."""
    import torch

    tensor = torch.from_numpy(img_512.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return model(tensor).squeeze(0).numpy()


@app.get("/api/health")
def health():
    model = get_model()
    return {"model_loaded": model is not None, "detail": _state["error"]}


@app.post("/api/analyse")
async def analyse(file: UploadFile = File(...)):
    model = get_model()
    if model is None:
        raise HTTPException(503, detail=f"The model isn't loaded: {_state['error']}.")

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail="This image is larger than 40 MB.")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, detail="This file couldn't be read as an image.")

    width, height = image.size
    model_input = np.asarray(image.resize((MODEL_INPUT, MODEL_INPUT), Image.BILINEAR), dtype=np.uint8)
    out = predict(model, model_input)

    # Coordinates were normalised per axis during training, so scale each axis by the original size.
    landmarks = [[float(out[2 * i]) * width, float(out[2 * i + 1]) * height] for i in range(19)]
    coords = {"S": landmarks[0], "N": landmarks[1], "A": landmarks[4], "B": landmarks[5]}
    steiner = diagnostic_math.calculate_steiner_analysis(coords)

    return {"width": width, "height": height, "landmarks": landmarks, "steiner": steiner}


app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web"), html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
