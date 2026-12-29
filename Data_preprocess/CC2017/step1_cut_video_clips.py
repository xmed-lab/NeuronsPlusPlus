"""Split the CC2017 stimulus movies into two-second clips."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import data_root, dataset_dir


def clip_video(source_file, target_file, start_time, stop_time):
    from moviepy.video.io.VideoFileClip import VideoFileClip

    with VideoFileClip(str(source_file)) as source:
        source.subclip(int(start_time), int(stop_time)).write_videofile(str(target_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=data_root() / "CC2017_Purdue")
    parser.add_argument("--data-root", type=Path, default=dataset_dir("cc2017"))
    args = parser.parse_args()

    stimuli = args.raw_root / "Stimuli" / "video_fmri_dataset" / "stimuli"
    if not stimuli.is_dir():
        parser.error(f"Missing CC2017 stimulus directory: {stimuli}")
    for split, prefix, count in (("Train", "seg", 18), ("Test", "test", 5)):
        target = args.data_root / "stimuli_clips" / split
        target.mkdir(parents=True, exist_ok=True)
        for movie in range(1, count + 1):
            source = stimuli / f"{prefix}{movie}.mp4"
            for j in range(240):
                name = f"{prefix}{movie}_{j + 1}.mp4"
                clip_video(source, target / name, 2 * j, 2 * (j + 1))


if __name__ == "__main__":
    main()
