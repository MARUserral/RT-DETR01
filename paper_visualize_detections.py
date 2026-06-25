import argparse
import csv
import os
import random
import shutil
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


DEFAULT_DATASET_ROOT = Path(
    os.getenv(
        "SFCHD_ROOT",
        str(Path.home() / "Desktop/科研工作区/RT-DETR/数据集/QY_final_dataset"),
    )
)
DEFAULT_MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(
            Path.home()
            / "Desktop/科研工作区/RT-DETR/实验结果/rtdetr_aifi_hilo_hwd_sfchd_b16_100e/train/weight/best.pt"
        ),
    )
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create clean single-image detection visualizations for paper figures."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to best.pt or last.pt.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT, help="SFCHD dataset root.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split to sample.")
    parser.add_argument(
        "--include-classes",
        default="person,helmet,safety_clothes,self_clothes,head,blur_head,blur_clothes",
        help="Comma-separated class names or ids that should be represented in selected examples.",
    )
    parser.add_argument("--num", type=int, default=8, help="Number of images to select.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducible selection.")
    parser.add_argument("--out-dir", type=Path, default=Path("paper_outputs/detection_examples"))
    parser.add_argument("--conf", type=float, default=0.45, help="Prediction confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="Prediction IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--line-width", type=int, default=2)
    parser.add_argument("--hide-conf", action="store_true", help="Hide confidence values on predicted images.")
    parser.add_argument("--hide-labels", action="store_true", help="Hide class names on predicted images.")
    parser.add_argument("--dry-run", action="store_true", help="Only select images and write the image list.")
    parser.add_argument(
        "--images",
        nargs="*",
        type=Path,
        default=None,
        help="Optional explicit image paths. If provided, automatic selection is skipped.",
    )
    return parser.parse_args()


def read_class_names(dataset_root):
    classes_file = dataset_root / "classes.txt"
    if not classes_file.exists():
        raise FileNotFoundError(f"Missing class file: {classes_file}")
    names = [line.strip() for line in classes_file.read_text().splitlines() if line.strip()]
    if not names:
        raise ValueError(f"No class names found in {classes_file}")
    return names


def parse_requested_classes(text, names):
    requested = []
    for raw in [part.strip() for part in text.split(",") if part.strip()]:
        if raw.isdigit():
            idx = int(raw)
        else:
            if raw not in names:
                raise ValueError(f"Unknown class '{raw}'. Available classes: {', '.join(names)}")
            idx = names.index(raw)
        if idx < 0 or idx >= len(names):
            raise ValueError(f"Class index out of range: {idx}")
        if idx not in requested:
            requested.append(idx)
    return requested


def split_file_candidates(dataset_root, split):
    candidates = [
        dataset_root / "new_split_yolo" / f"{split}.txt",
        dataset_root / "new_split_yolo" / f"{split}_autodl.txt",
        dataset_root / "yolo" / f"{split}.txt",
        dataset_root / f"{split}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_image_path(path_text, dataset_root):
    raw = Path(path_text.strip())
    if raw.exists():
        return raw
    by_name = dataset_root / "images" / raw.name
    if by_name.exists():
        return by_name
    return None


def list_split_images(dataset_root, split):
    split_file = split_file_candidates(dataset_root, split)
    if split_file:
        images = []
        for line in split_file.read_text().splitlines():
            if not line.strip():
                continue
            image = resolve_image_path(line, dataset_root)
            if image is not None:
                images.append(image)
        if images:
            return images

    image_dir = dataset_root / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def label_path_for_image(image_path, dataset_root):
    return dataset_root / "labels" / f"{image_path.stem}.txt"


def label_class_ids(image_path, dataset_root):
    label_path = label_path_for_image(image_path, dataset_root)
    if not label_path.exists():
        return []
    ids = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            ids.append(int(float(parts[0])))
        except ValueError:
            continue
    return ids


def score_image(class_ids, requested):
    requested_hits = len(set(class_ids) & set(requested))
    difficult_hits = sum(1 for idx in class_ids if idx in {5, 6})
    return requested_hits * 100 + difficult_hits * 20 + min(len(class_ids), 20)


def select_images(dataset_root, split, requested, num, seed, explicit_images=None):
    if explicit_images:
        selected = []
        for image in explicit_images:
            resolved = resolve_image_path(str(image), dataset_root)
            if resolved is None:
                raise FileNotFoundError(f"Image not found: {image}")
            selected.append(resolved)
        return selected[:num]

    rng = random.Random(seed)
    candidates = list_split_images(dataset_root, split)
    rng.shuffle(candidates)

    selected = []
    used = set()
    label_cache = {}
    for image in candidates:
        label_cache[image] = label_class_ids(image, dataset_root)

    for class_id in requested:
        matching = [img for img in candidates if img not in used and class_id in label_cache[img]]
        if not matching:
            continue
        matching.sort(key=lambda img: score_image(label_cache[img], requested), reverse=True)
        selected.append(matching[0])
        used.add(matching[0])
        if len(selected) >= num:
            return selected

    remaining = [img for img in candidates if img not in used]
    remaining.sort(key=lambda img: score_image(label_cache[img], requested), reverse=True)
    selected.extend(remaining[: max(0, num - len(selected))])
    return selected


def write_selection_files(selected, dataset_root, class_names, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    list_file = out_dir / "selected_images.txt"
    meta_file = out_dir / "selected_images.csv"
    originals_dir = out_dir / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)

    list_file.write_text("\n".join(str(path) for path in selected) + "\n")
    with meta_file.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "classes", "label_file"])
        for image in selected:
            ids = label_class_ids(image, dataset_root)
            names = sorted({class_names[idx] for idx in ids if 0 <= idx < len(class_names)})
            writer.writerow([str(image), ";".join(names), str(label_path_for_image(image, dataset_root))])
            shutil.copy2(image, originals_dir / image.name)
    return list_file, meta_file


def run_prediction(args, list_file):
    try:
        from ultralytics import RTDETR
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Cannot import ultralytics/torch. Run this script in the RT-DETR conda environment."
        ) from exc

    if not args.model.exists():
        raise FileNotFoundError(f"Model weight not found: {args.model}")

    model = RTDETR(str(args.model))
    predict_dir = args.out_dir / "predictions"
    model.predict(
        source=str(list_file),
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        project=str(predict_dir.parent),
        name=predict_dir.name,
        exist_ok=True,
        save=True,
        line_width=args.line_width,
        show_conf=not args.hide_conf,
        show_labels=not args.hide_labels,
    )
    return predict_dir


def main():
    args = parse_args()
    class_names = read_class_names(args.dataset_root)
    requested = parse_requested_classes(args.include_classes, class_names)
    selected = select_images(args.dataset_root, args.split, requested, args.num, args.seed, args.images)
    if not selected:
        raise RuntimeError("No images were selected. Check dataset paths and split files.")

    list_file, meta_file = write_selection_files(selected, args.dataset_root, class_names, args.out_dir)
    print(f"Selected {len(selected)} images.")
    print(f"Image list saved to: {list_file}")
    print(f"Selection metadata saved to: {meta_file}")
    print(f"Original images copied to: {args.out_dir / 'originals'}")

    if args.dry_run:
        print("Dry run only. Prediction was skipped.")
        return

    predict_dir = run_prediction(args, list_file)
    print(f"Predicted paper examples saved to: {predict_dir}")


if __name__ == "__main__":
    main()
