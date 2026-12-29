"""Generate HCP stimulus captions from the uncropped middle frames."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    parser.add_argument("--device", default="cuda", help="Visible Torch device.")
    args = parser.parse_args()
    frames = args.data_root / "video_frames"
    if not frames.is_dir():
        parser.error(f"Missing HCP frames: {frames}")

    import h5py
    import torch
    from lavis.models import load_model_and_preprocess
    from PIL import Image
    from tqdm import tqdm

    device = torch.device(args.device)
    model, vis_processors, _ = load_model_and_preprocess(
        name="blip2_t5", model_type="pretrain_flant5xxl", is_eval=True, device=device
    )
    captions = []
    for index in tqdm(range(1, 3041)):
        with Image.open(frames / f"video{index}_frames" / "0000012.jpg") as img:
            frame = vis_processors["eval"](img.convert("RGB")).unsqueeze(0).to(device)
        caption = model.generate({"image": frame, "prompt": "Question: What does this image describe? Answer:"})
        captions.append(caption[0])

    with h5py.File(args.data_root / "Video_Captions.h5", "w") as f:
        f.create_dataset("Captions", data=captions, dtype=h5py.string_dtype())


if __name__ == "__main__":
    main()
