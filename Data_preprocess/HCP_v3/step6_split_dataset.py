"""Slice HCP inputs in the group-aware split order. Generate this split with step6b first."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir

NUM_VIDEOS = 3040
NUM_FRAMES = 8


def validate_ids(train_ids, test_ids):
    """Validate zero-based global clip IDs without changing their order."""
    for ids in (train_ids, test_ids):
        if not ids or any(type(i) is not int or not 0 <= i < NUM_VIDEOS for i in ids):
            raise ValueError("Invalid HCP clip indices.")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate HCP clip indices.")
    if set(train_ids).intersection(test_ids):
        raise ValueError("HCP training and test indices overlap.")


def load_split_ids(root=None):
    """Read the embargoed split. Never fall back to a random split."""
    root = dataset_dir("hcp") if root is None else Path(root)
    path = root / "hcp_train_test_split_groupaware.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run step6b_group_aware_split.py first.")
    split = json.loads(path.read_text(encoding="utf-8"))
    if split.get("method") != "group_aware_block_embargo":
        raise ValueError("Expected a group-aware HCP split from step6b.")
    train, test = sorted(split["train"]), sorted(split["test"])
    validate_ids(train, test)
    return train, test, {**split, "train": train, "test": test}


def load_existing_ids(root):
    """Use the exact order of released tensors when only slicing GT_all_frames.pt."""
    import numpy as np

    ids = []
    for name in ("train", "test"):
        path = root / f"hcp_{name}_ids.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Supply the IDs from the preprocessed dataset.")
        ids.append(np.load(path, allow_pickle=False).tolist())
    validate_ids(*ids)
    used = root / "hcp_train_test_split_used.json"
    if used.is_file():
        split = json.loads(used.read_text(encoding="utf-8"))
        if split.get("method") != "group_aware_block_embargo":
            raise ValueError("Expected group-aware split metadata.")
        if [split["train"], split["test"]] != ids:
            raise ValueError("HCP index arrays disagree with the saved split.")
    return ids


def split_tensor(path, root, subsets, template):
    import torch

    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2 or tensor.shape[0] != NUM_VIDEOS:
        raise ValueError(f"Expected {NUM_VIDEOS} clips in {path.name}.")
    if path.name == "GT_all_frames.pt" and tensor.shape[1] != NUM_FRAMES:
        raise ValueError(f"Expected {NUM_FRAMES} frames per clip.")
    for name, ids in subsets.items():
        output = root / template.format(name)
        torch.save(tensor[ids], output)
        print(f"Saved {output.name} ({len(ids)} clips)")


def split_captions(root, subsets):
    import h5py
    import numpy as np

    with h5py.File(root / "Video_Captions.h5", "r") as f:
        captions = f["Captions"].asstr()[:]
    if len(captions) != NUM_VIDEOS:
        raise ValueError("Expected one caption per clip.")
    target = root / "blip2_annotation"
    target.mkdir(exist_ok=True)
    for name, ids in subsets.items():
        np.save(target / f"GT_{name}_caption_blip2.npy", captions[ids])
    print("Run tasks_construction/gen_GT_clip_embeds_hcp.py to encode the split captions.")


def split_masks(root, subsets):
    from tqdm import tqdm

    masks = root / "masks"
    source = masks / "mask_cls_hcp"
    records = json.loads((source / "mask_cls_dict_hcp.json").read_text(encoding="utf-8"))
    for name, ids in subsets.items():
        target = masks / f"mask_cls_hcp_{name}"
        target.mkdir(exist_ok=True)
        selected = {}
        for vid in tqdm(ids, desc=f"Linking {name} masks"):
            for frame in range(NUM_FRAMES):
                key = f"mask_{vid}_f{frame}"
                if key not in records:
                    continue
                selected[key] = records[key]
                for label_idx in records[key]:
                    if Path(label_idx).name != label_idx:
                        raise ValueError("Invalid mask filename component.")
                    filename = f"{key}_{label_idx}.png"
                    png = source / filename
                    link = target / filename
                    if not png.is_file():
                        continue
                    if link.is_symlink():
                        link.unlink()
                    if not link.exists():
                        link.symlink_to(Path("..") / source.name / filename)
        output = masks / f"mask_cls_dict_hcp_{name}.json"
        output.write_text(json.dumps(selected, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    parser.add_argument("--frames-only", action="store_true",
                        help="Prepare GT_{train,test}_3fps.pt from GT_all_frames.pt "
                             "and existing hcp_{train,test}_ids.npy without touching other data.")
    args = parser.parse_args()
    root = args.data_root
    frames = root / "GT_all_frames.pt"
    if args.frames_only:
        if not frames.is_file():
            parser.error(f"Missing {frames}. Supply the preprocessed frames or run step5.5.")
        train, test = load_existing_ids(root)
        split_tensor(frames, root, {"train": train, "test": test}, "GT_{}_3fps.pt")
        return

    train, test, split = load_split_ids(root)
    if not any((root / f"subj0{i}" / f"subj0{i}_train_fmri.pt").is_file() for i in (1, 2, 3)):
        parser.error("Missing full subject tensors. Run step5 or use --frames-only on preprocessed data.")
    subsets = {"train": train, "test": test}
    print(f"Group-aware split: {len(train)} train, {len(test)} test")
    import numpy as np

    for key in ("1", "2", "3"):
        # Step 5 stores the full tensor under the project alias only.
        alias = f"subj0{key}"
        source = root / alias / f"{alias}_train_fmri.pt"
        if source.is_file():
            split_tensor(source, root, subsets, alias + "_{}_fmri.pt")
        else:
            print(f"Skipping {alias}: no full tensor from step5.")
    if frames.is_file():
        split_tensor(frames, root, subsets, "GT_{}_3fps.pt")
    else:
        print("Skipping frames: GT_all_frames.pt missing. Run step5.5 first.")
    if (root / "Video_Captions.h5").is_file():
        split_captions(root, subsets)
    else:
        print("Skipping captions: Video_Captions.h5 missing.")
    if (root / "masks" / "mask_cls_hcp" / "mask_cls_dict_hcp.json").is_file():
        split_masks(root, subsets)
    else:
        print("Skipping masks: mask_cls_dict_hcp.json missing.")

    (root / "hcp_train_test_split_used.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    for name, ids in subsets.items():
        np.save(root / f"hcp_{name}_ids.npy", ids)


if __name__ == "__main__":
    main()
