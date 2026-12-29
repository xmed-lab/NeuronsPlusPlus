import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks
from npp_paths import REPO_ROOT, dataset_dir, output_root


def wrap_text(text, font, max_width):
    words = text.split(' ')
    lines, current = [], ''
    for word in words:
        test = current + (' ' if current else '') + word
        if font.getlength(test) <= max_width:
            current = test
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_multiline_text(draw, text, pos, font, text_color=(255,255,255), outline_color=(0,0,0)):
    x, y = pos
    for line in text.split('\n'):
        for dx in [-1,1,0,0,-1,1,-1,1]:
            for dy in [0,0,-1,1,-1,-1,1,1]:
                draw.text((x+dx, y+dy), line, font=font, fill=outline_color)
        draw.text((x, y), line, font=font, fill=text_color)
        y += font.getbbox(line)[3] - font.getbbox(line)[1] + 4


def build_coco_labels_fast(root_dir=None, save_dir=None, sample_interval=500000,
                           font_path=None, stimuli_dir=None):
    """Build COCO labels in NSD image order, optionally drawing sample previews."""
    root = Path(root_dir) if root_dir else dataset_dir("nsd")
    stimuli = Path(stimuli_dir) if stimuli_dir else root.parent / "NSD_fsLR" / "nsddata_stimuli"
    save_dir = Path(save_dir) if save_dir else output_root() / "check_label"
    font_path = font_path or REPO_ROOT / "generative_models" / "data" / "DejaVuSans.ttf"
    image_h5_path = tasks.require_file(root / "coco_images_224_float16.hdf5")
    caption_pt_path = root / "coco_image_caption.pt"
    output_h5_path = root / "coco_labels_224_float16.hdf5"
    coco_train_json = tasks.require_file(stimuli / "instances_train2017.json")
    coco_val_json = tasks.require_file(stimuli / "instances_val2017.json")
    nsd_info_csv = tasks.require_file(stimuli / "nsd_stim_info_merged.csv")

    import h5py
    import numpy as np
    import pandas as pd
    from pycocotools.coco import COCO
    from tqdm import tqdm

    def build_coco_map(coco_obj):
        annIds = coco_obj.getAnnIds()
        anns = coco_obj.loadAnns(annIds)
        coco_map = {}
        for ann in anns:
            img_id = ann['image_id']
            cat_id = ann['category_id']
            coco_map.setdefault(img_id, set()).add(cat_id)
        return coco_map

    coco_train = COCO(coco_train_json)
    coco_val = COCO(coco_val_json)
    cat_ids = coco_train.getCatIds()
    cat_names = [coco_train.loadCats(cid)[0]['name'] for cid in cat_ids]
    cat_id_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
    num_classes = len(cat_ids)
    print(f"[INFO] COCO num_classes = {num_classes}")

    coco_train_map = build_coco_map(coco_train)
    coco_val_map = build_coco_map(coco_val)
    print(f"[INFO] Built lookup maps: train={len(coco_train_map)}, val={len(coco_val_map)}")

    stim_info = pd.read_csv(nsd_info_csv, index_col=0)
    with h5py.File(image_h5_path, "r") as f:
        n_imgs = len(f["images"])
        if len(stim_info) != n_imgs:
            raise ValueError("NSD stimulus table and image count differ")
        # Load only preview rows, not the entire NSD image collection.
        preview = f["images"][::sample_interval] if sample_interval else []

    captions = []
    if sample_interval:
        from PIL import Image, ImageDraw, ImageFont

        save_dir.mkdir(parents=True, exist_ok=True)
        if caption_pt_path.is_file():
            import torch

            caps = torch.load(caption_pt_path, map_location="cpu", weights_only=False)
            captions = caps.get("captions", []) if isinstance(caps, dict) else caps
        try:
            font = ImageFont.truetype(str(font_path), 12)
        except OSError:
            font = ImageFont.load_default()

    labels_all = np.zeros((n_imgs, num_classes), dtype=np.float32)
    for idx in tqdm(range(n_imgs), desc="Building COCO labels (fast)"):
        subj_info = stim_info.iloc[idx]
        coco_id = subj_info['cocoId']
        split = subj_info['cocoSplit']
        coco_map = coco_train_map if "train" in split else coco_val_map

        if coco_id in coco_map:
            for cat_id in coco_map[coco_id]:
                labels_all[idx, cat_id_to_idx[cat_id]] = 1.0

        if sample_interval and idx % sample_interval == 0:
            img_np = preview[idx // sample_interval]
            if img_np.ndim == 3 and img_np.shape[0] == 3:
                img_np = np.transpose(img_np, (1, 2, 0))
            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            draw = ImageDraw.Draw(img_pil)
            cap = captions[idx] if idx < len(captions) else "<no_caption>"
            cats = [cat_names[i] for i in np.where(labels_all[idx] == 1)[0]]
            cats_str = ', '.join(cats[:12]) + ('...' if len(cats) > 12 else '')
            caption_lines = wrap_text(f"caption: {cap}", font, max_width=400)
            cats_lines = wrap_text(f"cats: {cats_str}", font, max_width=400)
            info_text = f"idx: {idx}\nCOCO_ID: {coco_id}\n" + "\n".join(caption_lines + cats_lines)
            draw_multiline_text(draw, info_text, (10, 10), font)
            save_path = save_dir / f"{idx:06d}.png"
            img_pil.save(save_path)
            print(f"[SAVED] {save_path}")

    with h5py.File(output_h5_path, 'w') as f:
        f.create_dataset('labels', data=labels_all, compression='gzip')
        f.attrs['num_classes'] = num_classes
        f.attrs['cat_ids'] = np.array(cat_ids)
        f.attrs['cat_names'] = np.asarray(cat_names, dtype="S")
    print(f"[DONE] Saved labels to {output_h5_path}")
    print(f"[CHECK] labels_all shape = {labels_all.shape}")


def main():
    cli = tasks.parser("Build COCO multi-label targets for NSD images.", "nsd")
    cli.add_argument("--stimuli-dir", type=Path, help="Folder containing COCO instance JSON and NSD metadata.")
    cli.add_argument("--save-dir", type=Path, help="Preview directory (defaults to NPP_OUTPUT_ROOT/check_label).")
    cli.add_argument("--sample-interval", type=int, default=500000, help="Set to zero to skip previews.")
    cli.add_argument("--font-path", type=Path)
    args = cli.parse_args()
    if args.sample_interval < 0:
        cli.error("--sample-interval cannot be negative")
    build_coco_labels_fast(args.data_dir, args.save_dir, args.sample_interval,
                           args.font_path, args.stimuli_dir)


if __name__ == "__main__":
    main()
