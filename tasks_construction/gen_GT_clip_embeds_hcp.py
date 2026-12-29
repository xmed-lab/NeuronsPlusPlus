import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def gen_captions_embeds(mode, clip_embedder, root_dir):
    import numpy as np
    import torch

    root = Path(root_dir)
    source = tasks.require_file(root / f"GT_{mode}_caption_blip2.npy")
    # HCP step 6 stores a NumPy object array. Use trusted local split files only.
    raw = np.load(source, allow_pickle=True)
    captions = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in raw]
    embeddings = tasks.caption_embeddings(captions, clip_embedder)
    torch.save(np.asarray(captions, dtype=object), root / f"GT_{mode}_caption_blip2.pt")
    torch.save(embeddings, root / f"GT_{mode}_caption_blip2_emb.pt")
    print(f"Saved {len(captions)} {mode} captions and embeddings in {root}")


def main():
    cli = tasks.parser("Encode HCP captions from the step 6 split.", "hcp", weights=True, splits=True)
    args = cli.parse_args()
    root = args.data_dir / "blip2_annotation"
    for mode in tasks.modes(args.mode):
        tasks.require_file(root / f"GT_{mode}_caption_blip2.npy")
    encoder = tasks.load_text_encoder(args.weights_dir)
    for mode in tasks.modes(args.mode):
        gen_captions_embeds(mode, encoder, root)


if __name__ == "__main__":
    main()
