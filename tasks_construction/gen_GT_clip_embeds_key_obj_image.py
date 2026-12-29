import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def main():
    args = tasks.parser("Encode NSD key object labels.", "nsd", weights=True).parse_args()
    root = args.data_dir / "masks"
    source = tasks.require_file(root / "key_objects_info.json")
    with source.open() as f:
        objects = json.load(f)

    import torch
    from tqdm import tqdm

    encoder = tasks.load_text_encoder(args.weights_dir)
    with torch.no_grad():
        for key in tqdm(sorted(objects, key=int)):
            _, embedding = encoder(objects[key]["category"])
            objects[key]["embeddings"] = embedding[0].cpu().half().tolist()

    target = root / "key_objects_info_with_emb.json"
    with target.open("w") as f:
        json.dump(objects, f)
    print(f"Saved {len(objects)} object embeddings to {target}")


if __name__ == "__main__":
    main()
