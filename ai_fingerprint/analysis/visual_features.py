"""Image embeddings for rendered model artifacts (SVG / HTML screenshots).

    from ai_fingerprint.analysis.visual_features import image_embeddings
    X = image_embeddings(paths, method="dino")      # [N, D] float32, L2-normalised

methods:
  hand : Lab colour histogram (background-suppressed) + 12x12 Lab layout + 12x12 edge density (no model needed)
  dino : DINOv2-base CLS token (structure / layout / texture)       -> /tmp/vision_models/dinov2-base
  clip : CLIP ViT-B/32 image tower (more semantic: "what is drawn") -> /tmp/vision_models/clip-vit-base-patch32
Models are loaded from VISION_MODELS (default /tmp/vision_models; see docs for the download command).
"""
from __future__ import annotations

import importlib.metadata as _md
import os
from pathlib import Path

import numpy as np
from PIL import Image

VISION_MODELS = Path(os.environ.get("VISION_MODELS", "/tmp/vision_models"))


def _patch_torchcodec() -> None:
    # the global env has torchcodec importable but without dist metadata, which breaks `transformers` imports
    orig = _md.version

    def version(name):
        try:
            return orig(name)
        except _md.PackageNotFoundError:
            if name == "torchcodec":
                return "0.0.0"
            raise
    _md.version = version


def _load_rgb(path) -> Image.Image:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _hand_one(path) -> np.ndarray:
    im = _load_rgb(path).resize((96, 96), Image.BILINEAR)
    lab = _srgb_to_lab(np.asarray(im, dtype=np.float64))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # dominant (most frequent) colour is the background: suppress it so thin drawings are not washed out
    q = (np.floor(L / 12.5) * 100 + np.floor((a + 128) / 32) * 10 + np.floor((b + 128) / 32)).astype(int).ravel()
    bg = np.bincount(q).argmax()
    keep = (q != bg)
    hist, _ = np.histogramdd(np.stack([L.ravel(), a.ravel(), b.ravel()], 1)[keep],
                             bins=(8, 8, 8), range=((0, 100), (-128, 128), (-128, 128)))
    hist = hist.ravel() / max(hist.sum(), 1.0)
    h = np.sqrt(hist)
    lay = np.asarray(Image.fromarray(np.uint8(np.clip(lab / np.array([100, 255, 255]) * 255 + np.array([0, 128, 128]), 0, 255)))
                     .resize((12, 12), Image.BOX), dtype=np.float64).ravel()
    gx = np.abs(np.diff(L, axis=1))[:-1, :]
    gy = np.abs(np.diff(L, axis=0))[:, :-1]
    edge = np.asarray(Image.fromarray(np.uint8(np.clip(np.hypot(gx, gy) * 4, 0, 255))).resize((12, 12), Image.BOX), dtype=np.float64).ravel()
    fill = np.array([keep.mean(), a.std() / 50, b.std() / 50, L.std() / 50])
    blocks = [h / (np.linalg.norm(h) or 1), (lay - lay.mean()) / (np.linalg.norm(lay - lay.mean()) or 1),
              edge / (np.linalg.norm(edge) or 1), fill / (np.linalg.norm(fill) or 1)]
    return np.concatenate(blocks)


def _norm(x: np.ndarray) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def image_embeddings(paths, method: str = "dino", device: str | None = None, batch: int = 64) -> np.ndarray:
    paths = [str(p) for p in paths]
    if method == "hand":
        return _norm(np.stack([_hand_one(p) for p in paths]))
    _patch_torchcodec()
    import torch
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    device = device or os.environ.get("VISION_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    if method == "dino":
        dino_src = str(VISION_MODELS / "dinov2-base") if (VISION_MODELS / "dinov2-base").exists() else "facebook/dinov2-base"
        proc = AutoImageProcessor.from_pretrained(dino_src)
        model = AutoModel.from_pretrained(dino_src, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32).to(device).eval()
    elif method == "clip":
        clip_src = str(VISION_MODELS / "clip-vit-base-patch32") if (VISION_MODELS / "clip-vit-base-patch32").exists() else "openai/clip-vit-base-patch32"
        proc = CLIPProcessor.from_pretrained(clip_src)
        model = CLIPModel.from_pretrained(clip_src, torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32).to(device).eval()
    else:
        raise ValueError(method)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = [_load_rgb(p) for p in paths[i:i + batch]]
            if method == "dino":
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, dtype)
                feat = model(pixel_values=px).last_hidden_state[:, 0]
            else:
                px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, dtype)
                feat = model.get_image_features(pixel_values=px)
            out.append(feat.float().cpu().numpy())
    return _norm(np.vstack(out))
