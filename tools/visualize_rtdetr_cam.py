#!/usr/bin/env python3
"""Generate RT-DETR CAM/heatmap visualizations for paper figures.

This script is intentionally self-contained and does not require pytorch-grad-cam.
It supports:
  - Eigen-CAM style feature-response maps, which are robust for detector papers.
  - Grad-CAM style maps, which backpropagate from the top detection scores.

Typical server usage:
  python tools/visualize_rtdetr_cam.py \
      --weights runs/train/exp/weights/best.pt \
      --source paper_outputs/compare_candidates/compare_list_autodl.txt \
      --out paper_outputs/cam/ours \
      --method eigencam \
      --layers auto \
      --show-boxes
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
torch = None
xywh2xyxy = None


def load_runtime():
    global torch, xywh2xyxy
    try:
        import torch as torch_mod  # type: ignore
        from ultralytics.nn.tasks import attempt_load_weights  # type: ignore
        from ultralytics.utils.ops import xywh2xyxy as xywh2xyxy_fn  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch and the local Ultralytics package are required. "
            "Run this inside your rtdetr conda environment."
        ) from exc
    torch = torch_mod
    xywh2xyxy = xywh2xyxy_fn
    return torch_mod, attempt_load_weights


def require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for CAM rendering. Install it with: "
            "pip install opencv-python"
        ) from exc
    return cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RT-DETR CAM visualization")
    parser.add_argument("--weights", required=True, help="Path to best.pt or last.pt")
    parser.add_argument(
        "--source",
        required=True,
        help="Image path, image directory, or txt file containing image paths.",
    )
    parser.add_argument("--out", default="paper_outputs/cam", help="Output directory")
    parser.add_argument(
        "--method",
        choices=["eigencam", "gradcam"],
        default="eigencam",
        help="eigencam is recommended for stable detector heatmaps.",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        default=["auto"],
        help="Top-level model.model layer indices, e.g. --layers 15 19 22 25, or auto.",
    )
    parser.add_argument(
        "--auto-count",
        type=int,
        default=1,
        help="When --layers auto, use the last N layers with 4D feature maps.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Square inference size")
    parser.add_argument("--device", default="0", help="cuda device id, cuda:0, or cpu")
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay alpha")
    parser.add_argument("--conf", type=float, default=0.25, help="Box display threshold")
    parser.add_argument(
        "--target-topk",
        type=int,
        default=20,
        help="Top detection scores used as Grad-CAM target.",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument("--show-boxes", action="store_true", help="Draw predictions")
    parser.add_argument("--hide-labels", action="store_true", help="Draw boxes only")
    parser.add_argument(
        "--list-layers",
        action="store_true",
        help="Print model.model layer indices and exit.",
    )
    return parser.parse_args()


def resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device.startswith("cuda"):
        return torch.device(device if torch.cuda.is_available() else "cpu")
    return torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")


def read_sources(source: str) -> list[Path]:
    path = Path(source)
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if path.suffix.lower() == ".txt":
        images: list[Path] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            images.append(Path(line))
        return images
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    raise FileNotFoundError(f"Unsupported source: {source}")


def tensor_from_image(image_path: Path, imgsz: int, device: torch.device):
    cv2 = require_cv2()
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    orig_h, orig_w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    image_float = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_float.transpose(2, 0, 1)).unsqueeze(0).to(device)
    return rgb, image_float, tensor, (orig_w, orig_h)


def first_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (list, tuple)):
        for item in output:
            found = first_tensor(item)
            if found is not None:
                return found
    if isinstance(output, dict):
        for item in output.values():
            found = first_tensor(item)
            if found is not None:
                return found
    return None


def to_feature_map(output: torch.Tensor | None) -> torch.Tensor | None:
    if output is None:
        return None
    if output.ndim == 4:
        return output
    if output.ndim == 3:
        b, n, c = output.shape
        side = int(math.sqrt(n))
        if side * side == n:
            return output.transpose(1, 2).reshape(b, c, side, side)
    return None


def extract_prediction_tensor(model_output) -> torch.Tensor:
    tensor = first_tensor(model_output)
    if tensor is None:
        raise RuntimeError("Cannot find tensor output from model forward.")
    if tensor.ndim == 3:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise RuntimeError(f"Unexpected prediction tensor shape: {tuple(tensor.shape)}")
    return tensor


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = np.nan_to_num(cam.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cam -= float(cam.min())
    denom = float(cam.max())
    if denom > 1e-8:
        cam /= denom
    return cam


def eigencam_from_activation(activation: torch.Tensor) -> np.ndarray:
    fmap = activation.detach().float().cpu()[0]
    c, h, w = fmap.shape
    features = fmap.reshape(c, h * w).T.numpy()
    features -= features.mean(axis=0, keepdims=True)
    try:
        _, _, vt = np.linalg.svd(features, full_matrices=False)
        cam = features @ vt[0]
    except np.linalg.LinAlgError:
        cam = features.mean(axis=1)
    cam = cam.reshape(h, w)
    return normalize_cam(np.maximum(cam, 0))


def gradcam_from_activation_gradient(activation: torch.Tensor, gradient: torch.Tensor) -> np.ndarray:
    fmap = activation.detach().float().cpu()[0]
    grad = gradient.detach().float().cpu()[0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = (weights * fmap).sum(dim=0).numpy()
    return normalize_cam(np.maximum(cam, 0))


def overlay_heatmap(image_float: np.ndarray, cam: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    cv2 = require_cv2()
    cam_resized = cv2.resize(cam, (image_float.shape[1], image_float.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = normalize_cam((1 - alpha) * image_float + alpha * heatmap)
    return np.uint8(255 * heatmap), np.uint8(255 * overlay)


def prediction_boxes(pred: torch.Tensor, names: dict | list, conf: float, orig_size: tuple[int, int]):
    if pred.shape[1] <= 5:
        return []
    logits = pred[:, 4:]
    scores, cls_idx = logits.max(dim=1)
    keep = scores > conf
    if not bool(keep.any()):
        return []
    boxes = xywh2xyxy(pred[keep, :4].detach().cpu())
    scores = scores[keep].detach().cpu()
    cls_idx = cls_idx[keep].detach().cpu()
    orig_w, orig_h = orig_size
    boxes[:, [0, 2]] *= orig_w
    boxes[:, [1, 3]] *= orig_h
    items = []
    for box, score, cls in zip(boxes.numpy(), scores.numpy(), cls_idx.numpy()):
        cls_int = int(cls)
        name = names[cls_int] if isinstance(names, list) else names.get(cls_int, str(cls_int))
        items.append((box, float(score), name, cls_int))
    return items


def draw_boxes(image: np.ndarray, boxes, hide_labels: bool) -> np.ndarray:
    canvas = image.copy()
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("Arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
    palette = [
        (229, 87, 86),
        (245, 133, 24),
        (76, 120, 168),
        (84, 162, 75),
        (114, 183, 178),
        (178, 121, 162),
        (255, 157, 166),
    ]
    for box, score, name, cls_int in boxes:
        color = palette[cls_int % len(palette)]
        x1, y1, x2, y2 = [int(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if not hide_labels:
            label = f"{name} {score:.2f}"
            bbox = draw.textbbox((x1, y1), label, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            y_text = max(0, y1 - text_h - 3)
            draw.rectangle([x1, y_text, x1 + text_w + 5, y_text + text_h + 3], fill=color)
            draw.text((x1 + 2, y_text), label, fill="white", font=font)
    return np.asarray(pil)


class FeatureHooks:
    def __init__(self, modules: Iterable[tuple[int, torch.nn.Module]]):
        self.activations: dict[int, torch.Tensor] = {}
        self.gradients: dict[int, torch.Tensor] = {}
        self.handles = []
        for idx, module in modules:
            self.handles.append(module.register_forward_hook(self._activation_hook(idx)))

    def _activation_hook(self, idx: int):
        def hook(_module, _inputs, output):
            fmap = to_feature_map(first_tensor(output))
            if fmap is None:
                return
            self.activations[idx] = fmap
            if fmap.requires_grad:
                fmap.register_hook(lambda grad, layer_idx=idx: self.gradients.__setitem__(layer_idx, grad))

        return hook

    def clear(self):
        self.activations.clear()
        self.gradients.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def list_layers(model: torch.nn.Module) -> None:
    for idx, module in enumerate(model.model):
        print(f"{idx:>3}: {module.__class__.__name__}")


def auto_select_layers(model: torch.nn.Module, tensor: torch.Tensor, count: int) -> list[int]:
    probes: dict[int, tuple[int, ...]] = {}
    handles = []

    def make_hook(idx: int):
        def hook(_module, _inputs, output):
            fmap = to_feature_map(first_tensor(output))
            if fmap is not None:
                probes[idx] = tuple(fmap.shape)

        return hook

    for idx, module in enumerate(model.model):
        handles.append(module.register_forward_hook(make_hook(idx)))
    with torch.no_grad():
        _ = model(tensor)
    for handle in handles:
        handle.remove()
    if not probes:
        raise RuntimeError("No 4D feature maps found. Use --list-layers to inspect the model.")
    selected = sorted(probes)[-max(1, count) :]
    print("Auto-selected CAM layers:")
    for idx in selected:
        print(f"  layer {idx}: shape={probes[idx]}")
    return selected


def make_contact_sheet(overlay_paths: list[Path], out_path: Path) -> None:
    if not overlay_paths:
        return
    thumbs = []
    cell_w, cell_h = 460, 320
    for path in overlay_paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (cell_w, cell_h), "white")
        bg.paste(image, ((cell_w - image.width) // 2, (cell_h - image.height) // 2))
        thumbs.append((path.stem.replace("_overlay", ""), bg))
    cols = min(3, len(thumbs))
    rows = math.ceil(len(thumbs) / cols)
    label_h = 26
    pad = 16
    canvas = Image.new(
        "RGB",
        (cols * cell_w + (cols + 1) * pad, rows * (cell_h + label_h) + (rows + 1) * pad),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    for i, (name, image) in enumerate(thumbs):
        row, col = divmod(i, cols)
        x = pad + col * (cell_w + pad)
        y = pad + row * (cell_h + label_h + pad)
        draw.text((x, y), name, fill=(30, 30, 30), font=font)
        canvas.paste(image, (x, y + label_h))
    canvas.save(out_path, quality=95)


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    out_dir = Path(args.out)
    _, attempt_load_weights_fn = load_runtime()
    cv2 = require_cv2()
    device = resolve_device(args.device)
    model = attempt_load_weights_fn(args.weights, device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(args.method == "gradcam")
    names = getattr(model, "names", {})

    if args.list_layers:
        list_layers(model)
        return

    images = read_sources(args.source)
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise RuntimeError(f"No images found in source: {args.source}")

    _, _, probe_tensor, _ = tensor_from_image(images[0], args.imgsz, device)
    if args.layers == ["auto"]:
        layer_indices = auto_select_layers(model, probe_tensor, args.auto_count)
    else:
        layer_indices = [int(item) for item in args.layers]
    selected_modules = [(idx, model.model[idx]) for idx in layer_indices]
    hooks = FeatureHooks(selected_modules)

    overlay_paths: list[Path] = []
    try:
        for image_path in images:
            print(f"Processing {image_path}")
            orig_rgb, image_float, tensor, orig_size = tensor_from_image(image_path, args.imgsz, device)
            if args.method == "gradcam":
                tensor.requires_grad_(True)
            hooks.clear()
            model.zero_grad(set_to_none=True)

            if args.method == "gradcam":
                output = model(tensor)
                pred = extract_prediction_tensor(output)
                scores = pred[:, 4:].max(dim=1).values
                topk = min(args.target_topk, scores.numel())
                target = scores.topk(topk).values.sum()
                if not target.requires_grad:
                    raise RuntimeError(
                        "Grad-CAM target has no gradient. Try --method eigencam, "
                        "or use a different --layers setting."
                    )
                target.backward(retain_graph=False)
                cams = []
                for idx in layer_indices:
                    if idx in hooks.activations and idx in hooks.gradients:
                        cams.append(gradcam_from_activation_gradient(hooks.activations[idx], hooks.gradients[idx]))
                if not cams:
                    raise RuntimeError("Grad-CAM failed: no gradients captured. Try --method eigencam.")
            else:
                with torch.no_grad():
                    output = model(tensor)
                pred = extract_prediction_tensor(output)
                cams = [eigencam_from_activation(hooks.activations[idx]) for idx in layer_indices if idx in hooks.activations]
                if not cams:
                    raise RuntimeError("Eigen-CAM failed: no activations captured.")

            cam = normalize_cam(np.mean([cv2.resize(c, (args.imgsz, args.imgsz)) for c in cams], axis=0))
            heatmap, overlay = overlay_heatmap(image_float, cam, args.alpha)
            heatmap = cv2.resize(heatmap, orig_size, interpolation=cv2.INTER_LINEAR)
            overlay = cv2.resize(overlay, orig_size, interpolation=cv2.INTER_LINEAR)

            if args.show_boxes:
                boxes = prediction_boxes(pred.detach(), names, args.conf, orig_size)
                overlay = draw_boxes(overlay, boxes, args.hide_labels)

            stem = image_path.stem
            Image.fromarray(orig_rgb).save(out_dir / f"{stem}_raw.jpg", quality=95)
            Image.fromarray(heatmap).save(out_dir / f"{stem}_heatmap.jpg", quality=95)
            overlay_path = out_dir / f"{stem}_overlay.jpg"
            Image.fromarray(overlay).save(overlay_path, quality=95)
            overlay_paths.append(overlay_path)
    finally:
        hooks.close()

    (out_dir / "cam_layers.txt").write_text(
        "\n".join(str(idx) for idx in layer_indices) + "\n", encoding="utf-8"
    )
    make_contact_sheet(overlay_paths, out_dir / "cam_contact_sheet.jpg")
    print(f"Saved CAM outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
