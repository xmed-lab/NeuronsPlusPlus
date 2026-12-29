import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def main():
    args = tasks.parser("Caption NSD images with BLIP-2.", "nsd", weights=True).parse_args()
    source = tasks.require_file(args.data_dir / "coco_images_224_float16.hdf5")

    import h5py
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    name = "Salesforce/blip2-opt-2.7b"
    options = dict(revision="51572668da0eb669e01a189dc22abe6088589a24",
                   cache_dir=str(args.weights_dir))
    processor = Blip2Processor.from_pretrained(name, **options)
    model = Blip2ForConditionalGeneration.from_pretrained(
        name, torch_dtype=dtype, **options
    ).to(device).eval()

    captions = []
    with h5py.File(source, "r") as data, torch.no_grad():
        images = data["images"]
        for i in tqdm(range(len(images))):
            pixels = images[i]
            if pixels.shape == (3, 224, 224):
                pixels = pixels.transpose(1, 2, 0)
            else:
                pixels = pixels.reshape(224, 224, 3)
            image = Image.fromarray((pixels * 255).astype(np.uint8))
            inputs = processor(images=image, return_tensors="pt").to(device, dtype)
            generated = model.generate(**inputs)
            captions.append(processor.batch_decode(generated, skip_special_tokens=True)[0].strip())

    target = args.data_dir / "coco_image_caption.pt"
    torch.save(np.asarray(captions), target)
    print(f"Saved {len(captions)} captions to {target}")


if __name__ == "__main__":
    main()
