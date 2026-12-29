"""Pack all HCP frames into GT_all_frames.pt for the group-aware split."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir

NUM_VIDEOS = 3040
FRAME_NAMES = [f"{i:07d}.jpg" for i in range(0, 24, 3)]
NUM_FRAMES = len(FRAME_NAMES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    args = parser.parse_args()
    source = args.data_root / "video_frames_new"
    if not source.is_dir():
        parser.error(f"Missing cropped HCP frames: {source}")

    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm

    frames = torch.empty(NUM_VIDEOS, NUM_FRAMES, 3, 224, 224, dtype=torch.float32)
    for vid in tqdm(range(NUM_VIDEOS), desc="Loading frames"):
        directory = source / f"video{vid + 1}_frames"
        for fid, name in enumerate(FRAME_NAMES):
            with Image.open(directory / name) as raw:
                image = raw.convert("RGB")
                if image.size != (224, 224):
                    image = image.resize((224, 224), Image.BILINEAR)
                array = np.array(image).astype(np.float32) / 255.0
                frames[vid, fid] = torch.from_numpy(array).permute(2, 0, 1)
    torch.save(frames, args.data_root / "GT_all_frames.pt")
    print(f"Saved GT_all_frames.pt with shape {tuple(frames.shape)}")


if __name__ == "__main__":
    main()
