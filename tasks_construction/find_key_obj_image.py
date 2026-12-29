import json
import os
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks
from tasks_construction.find_key_obj import (
    BACKGROUND_CATEGORIES,
    FOREGROUND_CATEGORIES,
    PRIORITY_CATEGORIES,
    all_list,
    calculate_center,
)
from npp_paths import output_root

# Keep the original helper imports available to existing callers.
__all__ = [
    "BACKGROUND_CATEGORIES", "FOREGROUND_CATEGORIES", "PRIORITY_CATEGORIES",
    "all_list", "calculate_center", "load_masks_from_png_image",
    "select_key_objects_for_image", "select_key_objects_for_all_images",
]


def load_masks_from_png_image(mask_dir, json_data):
    """
    Load masks and category information from PNG files for single images.
    :param mask_dir: Directory storing mask PNG files.
    :param json_data: JSON data containing category information.
    :return: Masks and category information organized by image.
    """
    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    masks = {}

    for mask_file in tqdm(os.listdir(mask_dir)):
        if not mask_file.endswith(".png"):
            continue

        # Parse the filename: mask_{image_id}_{label}.png
        match = re.match(r"mask_(\d+)_(\d+)\.png$", mask_file)
        if not match:
            continue

        image_id = int(match.group(1))
        label = match.group(2)

        mask_path = os.path.join(mask_dir, mask_file)
        with Image.open(mask_path) as image:
            mask_array = np.array(image.convert("L"))

        mask_key = f"mask_{image_id}"
        if mask_key not in json_data:
            continue
        label_dict = json_data[mask_key]
        if label not in label_dict:
            continue
        category_name = label_dict[label]

        if image_id not in masks:
            masks[image_id] = {}
        masks[image_id][int(label)] = {
            "segmentation": mask_array,
            "category": category_name
        }

    return masks


def select_key_objects_for_image(image_masks, top_k=1):
    """
    Select key objects for a single image.
    :param image_masks: Mask and category info for the image.
    :param top_k: Number of key objects to return.
    :return: List of key object names.
    """
    import numpy as np

    object_scores = {}

    for label, mask_info in image_masks.items():
        category_name = mask_info["category"]

        if category_name in BACKGROUND_CATEGORIES:
            continue

        # Use area ratio as score
        mask_area = np.sum(mask_info["segmentation"] > 0)
        image_area = mask_info["segmentation"].shape[0] * mask_info["segmentation"].shape[1]
        score = mask_area / image_area

        # Boost priority categories
        if category_name in PRIORITY_CATEGORIES:
            score *= 2

        object_scores[category_name] = score

    # Sort and select top_k
    sorted_objects = sorted(object_scores.items(), key=lambda x: x[1], reverse=True)
    key_objects = [obj for obj, _ in sorted_objects[:top_k]]
    return key_objects



def select_key_objects_for_all_images(masks, images, top_k=1, save_vis=False):
    """
    Select key objects for all images.
    :param masks: Mask info for all images.
    :param images: Images tensor [num_images, 3, H, W].
    :return: key objects dict and all_masks tensor [num_images, H, W].
    """
    import numpy as np
    import torch
    from tqdm import tqdm

    image_key_objects = {}
    all_masks = np.zeros((len(images), 224, 224), dtype=np.float32)  # store single-mask per image

    if save_vis:
        import matplotlib.pyplot as plt

        vis_dir = output_root() / "vis_key_object"
        vis_dir.mkdir(parents=True, exist_ok=True)

    for image_id, image_masks in tqdm(masks.items()):
        key_objects = select_key_objects_for_image(image_masks, top_k)
        if not key_objects:
            key_object_category = "None"
            mask_array = np.zeros((224, 224))
        else:
            key_object_category = key_objects[0]
            # pick mask of this category
            mask_array = np.zeros((224, 224))
            for label, mask_info in image_masks.items():
                if mask_info["category"] == key_object_category:
                    mask_array = mask_info["segmentation"]
                    break

        all_masks[image_id] = mask_array
        image_key_objects[image_id] = {"category": key_object_category}

        if save_vis:
            if isinstance(images[image_id], np.ndarray):
                image_np = np.transpose(images[image_id], (1, 2, 0))  # C,H,W -> H,W,C
            else:
                image_np = images[image_id].permute(1, 2, 0).numpy()
            fig, ax = plt.subplots(1,2, figsize=(10,5))
            ax[0].imshow((image_np*255).astype(np.uint8))
            ax[0].set_title("Original Image")
            ax[0].axis("off")
            ax[1].imshow(mask_array, cmap="gray")
            ax[1].set_title(f"Key Object Mask: {key_object_category}")
            ax[1].axis("off")
            plt.savefig(vis_dir / f"{image_id}.jpg")
            plt.close()

    all_masks = torch.from_numpy(all_masks)
    return image_key_objects, all_masks


def main():
    cli = tasks.parser("Select key objects from NSD image masks.", "nsd")
    cli.add_argument("--mask-dir", type=Path, help="Folder containing the mask PNGs.")
    args = cli.parse_args()
    root = args.data_dir / "masks"
    source = tasks.require_file(root / "all_masks_combined.json")
    images_path = tasks.require_file(args.data_dir / "coco_images_224_float16.hdf5")
    mask_dir = args.mask_dir or root / "COCO_73k_blip2_caption_mask"
    if not mask_dir.is_dir():
        cli.error(f"Mask directory not found: {mask_dir}")

    import h5py
    import torch

    with source.open() as f:
        masks = load_masks_from_png_image(mask_dir, json.load(f))
    if not masks:
        cli.error(f"No PNG masks matched {source.name} in {mask_dir}")
    with h5py.File(images_path, "r") as data:
        objects, tensor = select_key_objects_for_all_images(masks, data["images"], top_k=1)
    with (root / "key_objects_info.json").open("w") as f:
        json.dump(dict(sorted(objects.items())), f, indent=4)
    torch.save(tensor, root / "key_objects_masks.pt")
    print(f"Saved {len(objects)} key objects in {root}")


if __name__ == "__main__":
    main()
