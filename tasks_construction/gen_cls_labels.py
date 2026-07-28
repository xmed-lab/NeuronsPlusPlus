import os
import h5py
import numpy as np
from pycocotools.coco import COCO
from tqdm import tqdm
import torch
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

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

def build_coco_labels_fast(root_dir='/suanfs/usrhome/hnwang/Datasets/NSD',
                           save_dir='./check_label',
                           sample_interval=500000,
                           font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):

    os.makedirs(save_dir, exist_ok=True)

    image_h5_path = os.path.join(root_dir, 'coco_images_224_float16.hdf5')
    caption_pt_path = os.path.join(root_dir, 'coco_image_caption.pt')
    output_h5_path = os.path.join(root_dir, 'coco_labels_224_float16.hdf5')

    coco_train_json = os.path.join(root_dir.replace('NSD', 'NSD_fsLR'),
                                   'nsddata_stimuli/instances_train2017.json')
    coco_val_json = os.path.join(root_dir.replace('NSD', 'NSD_fsLR'),
                                 'nsddata_stimuli/instances_val2017.json')
    nsd_info_csv = os.path.join(root_dir.replace('NSD', 'NSD_fsLR'),
                                'nsddata_stimuli/nsd_stim_info_merged.csv')

    # ===============================
    # 初始化 COCO & 预构建映射
    # ===============================
    print("[INFO] Building category lookup maps...")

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

    # ===============================
    # 加载NSD映射 + 图像 + captions
    # ===============================
    stim_info = pd.read_csv(nsd_info_csv, index_col=0)
    num_images = len(stim_info)
    print(f"[INFO] Total NSD stimuli = {num_images}")

    with h5py.File(image_h5_path, 'r') as f:
        img_keys = list(f.keys())
        image_array = f[img_keys[0]][:]
        n_imgs = image_array.shape[0]
        print(f"[INFO] Found {n_imgs} images in {img_keys[0]}")

    if os.path.exists(caption_pt_path):
        coco_caps = torch.load(caption_pt_path, map_location='cpu')
        captions = coco_caps.get('captions', coco_caps) if isinstance(coco_caps, dict) else coco_caps
        print(f"[INFO] Loaded {len(captions)} captions from coco_image_caption.pt")
    else:
        print(f"[WARNING] Caption file not found: {caption_pt_path}")
        captions = ["<no_caption>"] * n_imgs

    labels_all = np.zeros((n_imgs, num_classes), dtype=np.float32)

    try:
        font = ImageFont.truetype(font_path, 12)
    except:
        font = ImageFont.load_default()
        print("[WARNING] Using default font.")

    # ===============================
    # 主循环
    # ===============================
    for idx in tqdm(range(n_imgs), desc="Building COCO labels (fast)"):
        subj_info = stim_info.iloc[idx]
        coco_id = subj_info['cocoId']
        split = subj_info['cocoSplit']
        coco_map = coco_train_map if "train" in split else coco_val_map

        if coco_id in coco_map:
            for cat_id in coco_map[coco_id]:
                labels_all[idx, cat_id_to_idx[cat_id]] = 1.0

        # 抽样保存
        if idx % sample_interval == 0:
            img_np = image_array[idx]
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
            save_path = os.path.join(save_dir, f"{idx:06d}.png")
            img_pil.save(save_path)
            print(f"[SAVED] {save_path}")

    # ===============================
    # 保存HDF5
    # ===============================
    with h5py.File(output_h5_path, 'w') as f:
        f.create_dataset('labels', data=labels_all, compression='gzip')
        f.attrs['num_classes'] = num_classes
        f.attrs['cat_ids'] = np.array(cat_ids)
        f.attrs['cat_names'] = np.string_(cat_names)
    print(f"[DONE] Saved labels to {output_h5_path}")
    print(f"[CHECK] labels_all shape = {labels_all.shape}")

if __name__ == "__main__":
    build_coco_labels_fast()
