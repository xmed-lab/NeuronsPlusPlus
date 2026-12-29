"""Generate the CC2017 frame captions with BLIP-2 and CLIP."""

import argparse
import random
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("cc2017"))
    parser.add_argument("--device", default="cuda", help="Visible Torch device.")
    parser.add_argument("--seed", type=int, help="Seed for random caption selection.")
    args = parser.parse_args()
    frames = args.data_root / "stimuli_frames"
    if not frames.is_dir():
        parser.error(f"Missing CC2017 frames: {frames}")

    import clip
    import h5py
    import torch
    from lavis.models import load_model_and_preprocess
    from PIL import Image
    from tqdm import tqdm

    rng = random.Random(args.seed)
    device = torch.device(args.device)
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    model, vis_processors, _ = load_model_and_preprocess(
        name="blip2_t5", model_type="pretrain_flant5xxl", is_eval=True, device=device
    )

    def load_frame(path, transform):
        with Image.open(path) as img:
            return transform(img.convert("RGB")).unsqueeze(0).to(device)

    @torch.no_grad()
    def caption_clip(directory):
        prompt = "Question: What does this image describe? Answer:"
        first = load_frame(directory / "0000000.jpg", vis_processors["eval"])
        last = load_frame(directory / "0000056.jpg", vis_processors["eval"])
        middle = load_frame(directory / "0000024.jpg", clip_preprocess)
        caption1 = model.generate({"image": first, "prompt": prompt})
        caption2 = model.generate({"image": last, "prompt": prompt})
        image = clip_model.encode_image(middle)
        text1 = clip_model.encode_text(clip.tokenize(caption1).to(device))
        text2 = clip_model.encode_text(clip.tokenize(caption2).to(device))
        diff = torch.cosine_similarity(image, text1) - torch.cosine_similarity(image, text2)
        if abs(diff.item()) <= 0.05:
            return caption1[0] if rng.random() >= 0.5 else caption2[0]
        return caption1[0] + ", and then " + caption2[0]

    for split, prefix, count in (("Train", "seg", 18), ("Test", "test", 5)):
        directory = frames / split
        captions = [
            caption_clip(directory / f"{prefix}{movie}_{j}")
            for movie in tqdm(range(1, count + 1), desc=split)
            for j in range(1, 241)
        ]
        with h5py.File(directory / f"{split}_captions_new.h5", "w") as f:
            f.create_dataset(f"{split}_captions", data=captions, dtype=h5py.string_dtype())


if __name__ == "__main__":
    main()
