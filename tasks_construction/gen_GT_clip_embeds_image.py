import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def caption_file(root, explicit=None):
    if explicit is not None:
        return tasks.require_file(explicit)
    current = root / "coco_image_caption.pt"
    legacy = root / "coco_caption_blip2.pt"
    if not current.exists() and legacy.is_file():
        return legacy
    return tasks.require_file(current)


def gen_captions_embeds(clip_embedder, root_dir=None, captions_path=None):
    import torch
    from npp_paths import dataset_dir

    root = Path(root_dir) if root_dir else dataset_dir("nsd")
    source = caption_file(root, captions_path)
    # caption.py stores a NumPy array. Only use trusted local caption files.
    captions = torch.load(source, map_location="cpu", weights_only=False)
    if isinstance(captions, dict):
        captions = captions["captions"]
    embeddings = tasks.caption_embeddings(captions, clip_embedder)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "coco_image_caption_emb.pt"
    torch.save(embeddings, target)
    print(f"Saved {len(captions)} embeddings to {target}")


def main():
    cli = tasks.parser("Encode NSD image captions.", "nsd", weights=True)
    cli.add_argument("--captions", type=Path,
                     help="Override coco_image_caption.pt (legacy fallback: coco_caption_blip2.pt).")
    args = cli.parse_args()
    source = caption_file(args.data_dir, args.captions)
    gen_captions_embeds(tasks.load_text_encoder(args.weights_dir), args.data_dir, source)


if __name__ == "__main__":
    main()
