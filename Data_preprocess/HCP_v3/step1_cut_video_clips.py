"""Cut HCP movie stimuli into one-second clips in global clip order."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import data_root, dataset_dir

VIDEO_NAMES = (
    "7T_MOVIE1_CC1_v2.mp4", "7T_MOVIE2_HO1_v2.mp4",
    "7T_MOVIE3_CC2_v2.mp4", "7T_MOVIE4_HO2_v2.mp4",
)


def clip_video(source_file, target_file, start_time, stop_time):
    from moviepy.video.io.VideoFileClip import VideoFileClip

    with VideoFileClip(str(source_file)) as source:
        source.subclip(int(start_time), int(stop_time)).write_videofile(str(target_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=data_root() / "HCP")
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    parser.add_argument("--clip-times", type=Path, default=Path(__file__).with_name("clip_times_24.npy"),
                        help="Trusted HCP frame ranges (NumPy object file).")
    args = parser.parse_args()

    video_dir = args.raw_root / "movie_stimulus_2025" / "Post_20140821_version"
    if not video_dir.is_dir():
        parser.error(f"Missing HCP movie directory: {video_dir}")

    import numpy as np

    clips = np.load(args.clip_times, allow_pickle=True).item()
    # Retain the original spelling for existing HCP preprocessing directories.
    output = args.data_root / "Stumuli_videos"
    output.mkdir(parents=True, exist_ok=True)
    index = 1
    for movie, name in enumerate(VIDEO_NAMES, start=1):
        for start, end in clips[str(movie)][:, :2]:
            for second in np.arange(start / 24, end / 24).astype(int):
                clip_video(video_dir / name, output / f"clip_{index}.mp4", second, second + 1)
                index += 1


if __name__ == "__main__":
    main()
