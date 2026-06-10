import os
from pathlib import Path


SH17_ROOT = Path(os.getenv('SH17_ROOT', '/root/autodl-tmp/datasets/sh17')).resolve()
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
SPLITS = (
    (('train_files.txt',), 'train_files_autodl.txt'),
    (('val_files.txt', 'test_files.txt'), 'val_files_autodl.txt'),
)


def image_index(root):
    files = {}
    for path in root.rglob('*'):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            files.setdefault(path.name, path.resolve())
    return files


def resolve_image(raw_line, index):
    raw_line = raw_line.strip()
    if not raw_line:
        return None

    path = Path(raw_line)
    candidates = []
    if path.is_absolute():
        candidates.append(path)
        candidates.append(SH17_ROOT / 'images' / path.name)
    else:
        candidates.append(SH17_ROOT / path)
        candidates.append(SH17_ROOT / 'images' / path.name)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return index.get(path.name)


def convert_split(input_names, output_name, index):
    input_path = next((SH17_ROOT / name for name in input_names if (SH17_ROOT / name).exists()), None)
    output_path = SH17_ROOT / output_name
    if input_path is None:
        print(f"skip {output_name}, none of {', '.join(input_names)} exists.")
        return

    resolved = []
    missing = []
    for line in input_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        image_path = resolve_image(line, index)
        if image_path is None:
            missing.append(line)
        else:
            resolved.append(str(image_path))

    output_path.write_text('\n'.join(resolved) + '\n', encoding='utf-8')
    print(f'{input_path.name} -> {output_name}: {len(resolved)} images')
    if missing:
        print(f'warning: {len(missing)} image paths could not be resolved. first 5:')
        for item in missing[:5]:
            print(f'  {item}')


if __name__ == '__main__':
    if not SH17_ROOT.exists():
        raise FileNotFoundError(f'SH17_ROOT does not exist: {SH17_ROOT}')

    index = image_index(SH17_ROOT)
    print(f'found {len(index)} images under {SH17_ROOT}')
    for input_names, output_name in SPLITS:
        convert_split(input_names, output_name, index)
