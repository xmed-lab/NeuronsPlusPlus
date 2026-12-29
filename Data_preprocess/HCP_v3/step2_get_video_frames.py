"""Extract eight frames per HCP movie clip."""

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
            if i % 3 == 0 and i < 24:
                Image.fromarray(frame).save(target / f"{i:07d}.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    args = parser.parse_args()

    from tqdm import tqdm

    for index in tqdm(range(1, 3041)):
        video = args.data_root / "Stumuli_videos" / f"clip_{index}.mp4"
        if not video.is_file():
            parser.error(f"Missing clip: {video}")
        frames = args.data_root / "video_frames" / f"video{index}_frames"
        get_frames(video, frames, 512, 512)


if __name__ == "__main__":
    main()
