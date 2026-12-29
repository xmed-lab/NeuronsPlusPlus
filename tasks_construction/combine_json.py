import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def main():
    cli = tasks.parser("Merge per-image NSD mask metadata.", "nsd")
    cli.add_argument("--mask-dir", type=Path, help="Folder containing the input JSON files.")
    args = cli.parse_args()
    mask_root = args.data_dir / "masks"
    source = args.mask_dir or mask_root / "COCO_73k_blip2_caption_mask"
    target = mask_root / "all_masks_combined.json"
    combined = {}
    for path in sorted(source.glob("*.json")):
        if path.resolve() != target.resolve():
            with path.open() as f:
                combined[path.stem] = json.load(f)
    if not combined:
        cli.error(f"No input JSON files in {source}")
    mask_root.mkdir(parents=True, exist_ok=True)
    with target.open("w") as f:
        json.dump(combined, f, indent=4)
    print(f"Saved {len(combined)} masks to {target}")


if __name__ == "__main__":
    main()
