import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import npp_paths as paths

import argparse


def main():
    parser = argparse.ArgumentParser(description="Caption reconstructed frames")
    parser.add_argument("--dataset", default="cc2017", choices=["cc2017", "hcp"])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--mode", default="base")
    parser.add_argument("--root_dir", default=str(paths.output_root()))
    parser.add_argument("--weights_dir", default=str(paths.weights_root()))
    parser.add_argument("--subj", type=int, default=1)
    args = parser.parse_args()
    frames_dir = Path(args.root_dir) / f"exp_{args.exp}/subj_{args.subj}/inference_results-{args.mode}/frames_generated"
    video = frames_dir / f"video_subj0{args.subj}_recons.pt"
    image = frames_dir / f"image_subj0{args.subj}_recons.pt"
    recons_path = video if args.dataset == "hcp" or video.is_file() else image
    if not recons_path.is_file():
        parser.error(f"Missing reconstructions in {frames_dir}. Run reconstruction first.")

    import numpy as np
    import torch
    from torchvision import transforms
    from transformers import Blip2Processor, Blip2ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "Salesforce/blip2-opt-2.7b"
    options = dict(revision="51572668da0eb669e01a189dc22abe6088589a24", cache_dir=args.weights_dir)
    processor = Blip2Processor.from_pretrained(model_id, **options)
    model = Blip2ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, **options
    ).to(device)
    images = torch.load(recons_path, map_location="cpu")
    captions = []
    for image in images:
        inputs = processor(images=transforms.ToPILImage()(image), return_tensors="pt").to(device, torch.float16)
        generated = model.generate(**inputs)
        captions.append(processor.batch_decode(generated, skip_special_tokens=True)[0].strip())
    destination = frames_dir / "pred_test_caption.pt"
    torch.save(np.asarray(captions), destination)
    print(f"Saved {len(captions)} captions to {destination}")


if __name__ == "__main__":
    main()
