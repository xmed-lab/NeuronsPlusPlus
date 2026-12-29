import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


DEFAULT_ANNOTATIONS = Path(__file__).resolve().parent


def gen_captions_embeds(mode, clip_embedder, root_dir=None, annotations_dir=DEFAULT_ANNOTATIONS):
    import numpy as np
    import torch
    from npp_paths import dataset_dir

    root = Path(root_dir) if root_dir else dataset_dir("cc2017") / "qwen_annotation"
    source = tasks.require_file(Path(annotations_dir) / f"qwen_{mode}_caption_tag.json")
    with source.open() as f:
        captions = [row["caption"] for row in json.load(f)]
    embeddings = tasks.caption_embeddings(captions, clip_embedder)
    root.mkdir(parents=True, exist_ok=True)
    torch.save(np.asarray(captions), root / f"GT_{mode}_caption_qwen.pt")
    torch.save(embeddings, root / f"GT_{mode}_caption_qwen_emb.pt")
    print(f"Saved {len(captions)} {mode} captions and embeddings in {root}")


def main():
    cli = tasks.parser("Encode the released CC2017 Qwen captions.", "cc2017", weights=True, splits=True)
    cli.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS,
                     help="Folder containing qwen_{train,test}_caption_tag.json.")
    args = cli.parse_args()
    for mode in tasks.modes(args.mode):
        tasks.require_file(args.annotations_dir / f"qwen_{mode}_caption_tag.json")
    encoder = tasks.load_text_encoder(args.weights_dir)
    for mode in tasks.modes(args.mode):
        gen_captions_embeds(mode, encoder, args.data_dir / "qwen_annotation", args.annotations_dir)


if __name__ == "__main__":
    main()
