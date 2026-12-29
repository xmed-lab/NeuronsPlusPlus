"""Extract every eighth frame from each CC2017 clip."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir


def get_frames(video_path, target_path, width, height):
    from moviepy.video.io.VideoFileClip import VideoFileClip
    from PIL import Image

    target = Path(target_path)
    target.mkdir(parents=True, exist_ok=True)
    with VideoFileClip(str(video_path), target_resolution=(width, height),
                       resize_algorithm="bilinear") as clip:
        for i, frame in enumerate(clip.iter_frames()):
            if i % 8 == 0:
                Image.fromarray(frame).save(target / f"{i:07d}.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("cc2017"))
    parser.add_argument("--start-clip", type=int, default=1,
                        help="First clip per movie, 1–240 (use 239 for a two-clip tail).")
    args = parser.parse_args()
    if not 1 <= args.start_clip <= 240:
        parser.error("--start-clip must be in the range 1–240")

    from tqdm import tqdm

    for split, prefix, count in (("Train", "seg", 18), ("Test", "test", 5)):
        for movie in tqdm(range(1, count + 1), desc=split):
            for j in range(args.start_clip, 241):
                stem = f"{prefix}{movie}_{j}"
                path = args.data_root / "stimuli_clips" / split / f"{stem}.mp4"
                if not path.is_file():
                    parser.error(f"Missing clip: {path}")
                get_frames(path, args.data_root / "stimuli_frames" / split / stem, 512, 512)


if __name__ == "__main__":
    main()
