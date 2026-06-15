import os
from pathlib import Path


SFCHD_ROOT = Path(os.getenv('SFCHD_ROOT', '/root/autodl-tmp/datasets/sfchd/QY_final_dataset')).resolve()
SPLIT_DIR = Path(os.getenv('SFCHD_SPLIT_DIR', 'new_split_yolo'))
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SPLITS = (
    ('train.txt', 'train_autodl.txt'),
    ('val.txt', 'val_autodl.txt'),
    ('test.txt', 'test_autodl.txt'),
)


def image_index(root):
    files = {}
    for path in (root / 'images').rglob('*'):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            files.setdefault(path.name, []).append(path.resolve())
    return files


def resolve_image(raw_line, split_dir, index):
    raw_line = raw_line.strip()
    if not raw_line:
        return None

    path = Path(raw_line)
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend((
            SFCHD_ROOT / path,
            split_dir / path,
            SFCHD_ROOT / 'images' / path,
            SFCHD_ROOT / 'images' / path.name,
        ))

    parts = path.parts
    if 'images' in parts:
        image_part = Path(*parts[parts.index('images'):])
        candidates.append(SFCHD_ROOT / image_part)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    hits = index.get(path.name, [])
    if len(hits) == 1:
        return hits[0]
    return None


def expected_label_path(image_path):
    parts = image_path.parts
    if 'images' not in parts:
        return SFCHD_ROOT / 'labels' / f'{image_path.stem}.txt'

    image_index_in_path = parts.index('images')
    relative_image = Path(*parts[image_index_in_path + 1:])
    return SFCHD_ROOT / 'labels' / relative_image.with_suffix('.txt')


def convert_split(input_name, output_name, split_dir, index):
    input_path = split_dir / input_name
    output_path = split_dir / output_name
    if not input_path.exists():
        print(f'skip {output_name}, {input_path} does not exist.')
        return

    resolved = []
    missing_images = []
    missing_labels = []
    for line in input_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        image_path = resolve_image(line, split_dir, index)
        if image_path is None:
            missing_images.append(line)
            continue

        label_path = expected_label_path(image_path)
        if not label_path.exists():
            missing_labels.append(str(label_path))
        resolved.append(str(image_path))

    output_path.write_text('\n'.join(resolved) + '\n', encoding='utf-8')
    print(f'{input_path.name} -> {output_path.name}: {len(resolved)} images')
    if missing_images:
        print(f'warning: {len(missing_images)} image paths could not be resolved. first 5:')
        for item in missing_images[:5]:
            print(f'  {item}')
    if missing_labels:
        print(f'warning: {len(missing_labels)} expected labels do not exist. first 5:')
        for item in missing_labels[:5]:
            print(f'  {item}')


if __name__ == '__main__':
    if not SFCHD_ROOT.exists():
        raise FileNotFoundError(f'SFCHD_ROOT does not exist: {SFCHD_ROOT}')

    split_dir = SFCHD_ROOT / SPLIT_DIR
    if not split_dir.exists():
        raise FileNotFoundError(f'SFCHD split directory does not exist: {split_dir}')

    index = image_index(SFCHD_ROOT)
    print(f'found {sum(len(paths) for paths in index.values())} images under {SFCHD_ROOT / "images"}')
    for input_name, output_name in SPLITS:
        convert_split(input_name, output_name, split_dir, index)
