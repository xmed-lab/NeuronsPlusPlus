"""Shared dataset options and lazy model construction for the annotation commands."""

import argparse
import os
from pathlib import Path

from npp_paths import dataset_dir, weights_root


def parser(description, dataset, *, weights=False, splits=False):
    cli = argparse.ArgumentParser(description=description)
    if dataset is None:
        cli.add_argument("--dataset", choices=("cc2017", "hcp"), default="cc2017")
    cli.add_argument(
        "--data-dir", "--root-dir", "--root_dir", type=Path,
        default=dataset_dir(dataset) if dataset else None,
        help="Dataset directory (defaults to the dataset under NPP_DATA_ROOT).",
    )
    if weights:
        cli.add_argument("--weights-dir", "--weights_dir", type=Path, default=weights_root(),
                         help="Model cache directory (defaults to NPP_WEIGHTS_ROOT).")
    if splits:
        cli.add_argument("--mode", choices=("train", "test", "all"), default="all")
    return cli


def modes(mode):
    return ("train", "test") if mode == "all" else (mode,)


def require_file(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Required file not found: {path}")
    return path


def download(repo_id, dataset, *, ignore_patterns=None):
    cli = parser(f"Download {repo_id} from Hugging Face.", dataset)
    cli.add_argument("--revision", default="main")
    cli.add_argument("--include", nargs="+", help="Only download matching files or glob patterns.")
    args = cli.parse_args()

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(args.data_dir),
        token=os.environ.get("HF_TOKEN"),
        allow_patterns=args.include,
        ignore_patterns=None if args.include else ignore_patterns,
    )


def load_text_encoder(cache_dir):
    import torch
    from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir=str(cache_dir),
        device=device,
    ).to(device).eval()


def caption_embeddings(captions, encoder):
    import torch
    from tqdm import tqdm

    with torch.no_grad():
        return torch.stack([encoder(text)[1][0].cpu() for text in tqdm(captions)])
