"""Center-crop HCP frames to 420 pixels and resize to 512 pixels."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir


def process_image(image_path, output_path):
    from PIL import Image

    with Image.open(image_path) as img:
        left = (img.width - 420) // 2
        top = (img.height - 420) // 2
        cropped = img.crop((left, top, left + 420, top + 420))
        cropped.resize((512, 512)).save(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    args = parser.parse_args()

    from tqdm import tqdm

    for index in tqdm(range(1, 3041)):
        source = args.data_root / "video_frames" / f"video{index}_frames"
        if not source.is_dir():
            parser.error(f"Missing frame directory: {source}")
        target = args.data_root / "video_frames_new" / source.name
        target.mkdir(parents=True, exist_ok=True)
        for frame in range(0, 24, 3):
            name = f"{frame:07d}.jpg"
            process_image(source / name, target / name)


if __name__ == "__main__":
    main()
