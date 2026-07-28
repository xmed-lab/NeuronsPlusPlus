import torch
from torch.utils.data.dataset import Dataset
import open_clip
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import random
from collections import defaultdict




import random
import torch
from collections import defaultdict

def nsd_collate_force_all_subj(batch, dataset, per_subj_batch=4):
    """
    目标：只返回拍平后的对齐版，不保留 [S,B,...] 结构。
    返回:
      - subj_list: [S]
      - voxel: list[S]，每个 Tensor [B, 1, V_s]
      - pixel_values: [N, 1, C, H, W]
      - text: [N, 1, D]
      - cls_label: [N, 1]
      - （可选）clip_tokens: [N, 1, T], key_obj_masks: [N, 1, ...], key_obj_cls: list[N]
    """
    subj_groups = defaultdict(list)
    for sample in batch:
        subj_groups[sample["subj_idx"]].append(sample)

    all_subj = sorted(set(dataset.all_subj_idx))
    subj_to_pool = {}
    for i, sid in enumerate(dataset.all_subj_idx):
        subj_to_pool.setdefault(sid, []).append(i)

    has_clip  = "clip_tokens"   in batch[0]
    has_masks = "key_obj_masks" in batch[0]
    has_cls   = "key_obj_cls"   in batch[0]
    has_cls_label = "cls_label" in batch[0]   # 👈 新增

    # ---- 每 subj 恰好 per_subj_batch 个样本 ----
    for sid in all_subj:
        cur = subj_groups.get(sid, [])
        if len(cur) >= per_subj_batch:
            subj_groups[sid] = random.sample(cur, per_subj_batch)
        else:
            need = per_subj_batch - len(cur)
            pool = subj_to_pool[sid]
            fill_idxs = [random.choice(pool) for _ in range(need)]
            cur += [dataset[idx] for idx in fill_idxs]
            subj_groups[sid] = cur

    # ---- 组装输出 ----
    out = {"subj_list": all_subj}
    voxel_list = []
    px_flat, txt_flat = [], []
    if has_clip:  clip_flat  = []
    if has_masks: masks_flat = []
    if has_cls:   cls_flat   = []
    if has_cls_label: cls_label_flat = []  # 👈 新增

    def stack_key(samples, key):
        tensors = []
        for s in samples:
            v = s[key]
            if not torch.is_tensor(v):
                v = torch.tensor(v)
            tensors.append(v)
        return torch.stack(tensors, dim=0)

    for sid in out["subj_list"]:
        samples = subj_groups[sid]

        voxels_B = torch.stack([s["voxel"] for s in samples], dim=0)  # [B, 1, V_s]
        voxel_list.append(voxels_B)

        px_B = stack_key(samples, "pixel_values")
        txt_B = stack_key(samples, "text")
        px_flat.append(px_B)
        txt_flat.append(txt_B)

        if has_clip:
            clip_B = stack_key(samples, "clip_tokens")
            clip_flat.append(clip_B)
        if has_masks:
            masks_B = stack_key(samples, "key_obj_masks")
            masks_flat.append(masks_B)
        if has_cls:
            cls_flat.extend([s["key_obj_cls"] for s in samples])
        if has_cls_label:
            cls_label_B = stack_key(samples, "cls_label")  # [B]
            cls_label_flat.append(cls_label_B)

    # ---- 拍平并堆叠 ----
    px_flat  = torch.cat(px_flat,  dim=0)  # [N, 1, C, H, W]
    txt_flat = torch.cat(txt_flat, dim=0)  # [N, 1, D]
    out["voxel"]        = voxel_list
    out["pixel_values"] = px_flat
    out["text"]         = txt_flat

    if has_clip:
        out["clip_tokens"] = torch.cat(clip_flat, dim=0)
    if has_masks:
        out["key_obj_masks"] = torch.cat(masks_flat, dim=0)
    if has_cls:
        out["key_obj_cls"] = cls_flat
    if has_cls_label:  # 👈 新增
        out["cls_label"] = torch.cat(cls_label_flat, dim=0)  # [N, 1]

    return out



def nsd_collate_random_subj(batch, dataset):
    """
    不再强制每个 subj 都出现/补齐。
    输出结构尽量保持和 train_i1.py 现有 multi_subject 分支兼容：
      - subj_list: 本 batch 里出现过的 subject（排序后）
      - voxel: list[len(subj_list)]，每个 Tensor [B_s, 1, V_s]
      - pixel_values/text/clip_tokens/key_obj_masks/cls_label: 直接拍平成 [N, ...]
      - subj_ids_flat: [N] 每个 sample 对应的 subject id（可选但很有用）
    """
    subj_groups = defaultdict(list)
    for sample in batch:
        subj_groups[sample["subj_idx"]].append(sample)

    subj_list = sorted(subj_groups.keys())

    has_clip  = "clip_tokens"   in batch[0]
    has_masks = "key_obj_masks" in batch[0]
    has_cls   = "key_obj_cls"   in batch[0]
    has_cls_label = "cls_label" in batch[0]
    has_keyobj_emb = "key_obj_text_embed" in batch[0]


    def stack_key(samples, key):
        tensors = []
        for s in samples:
            v = s[key]
            if not torch.is_tensor(v):
                v = torch.tensor(v)
            tensors.append(v)
        return torch.stack(tensors, dim=0)

    voxel_list = []
    px_flat, txt_flat = [], []
    subj_ids_flat = []
    if has_clip:  clip_flat  = []
    if has_masks: masks_flat = []
    if has_cls:   cls_flat   = []
    if has_cls_label: cls_label_flat = []
    if has_keyobj_emb: keyobj_emb_flat = []


    for sid in subj_list:
        samples = subj_groups[sid]

        # [B_s, 1, V_s]
        voxels_B = torch.stack([s["voxel"] for s in samples], dim=0)
        voxel_list.append(voxels_B)

        px_B  = stack_key(samples, "pixel_values")
        txt_B = stack_key(samples, "text")
        px_flat.append(px_B)
        txt_flat.append(txt_B)

        subj_ids_flat.extend([sid] * len(samples))

        if has_clip:
            clip_flat.append(stack_key(samples, "clip_tokens"))
        if has_masks:
            masks_flat.append(stack_key(samples, "key_obj_masks"))
        if has_cls:
            cls_flat.extend([s["key_obj_cls"] for s in samples])
        if has_cls_label:
            cls_label_flat.append(stack_key(samples, "cls_label"))
        if has_keyobj_emb:
            keyobj_emb_flat.append(stack_key(samples, "key_obj_text_embed"))

    out = {}
    out["subj_list"]     = subj_list
    out["voxel"]         = voxel_list
    out["pixel_values"]  = torch.cat(px_flat,  dim=0)
    out["text"]          = torch.cat(txt_flat, dim=0)
    out["subj_ids_flat"] = torch.tensor(subj_ids_flat, dtype=torch.long)

    if has_clip:
        out["clip_tokens"] = torch.cat(clip_flat, dim=0)
    if has_masks:
        out["key_obj_masks"] = torch.cat(masks_flat, dim=0)
    if has_cls:
        out["key_obj_cls"] = cls_flat
    if has_cls_label:
        out["cls_label"] = torch.cat(cls_label_flat, dim=0)
    if has_keyobj_emb:
        out["key_obj_text_embed"] = torch.cat(keyobj_emb_flat, dim=0)

    return out


class NSD_Dataset(Dataset):
    def __init__(self, subj_list, voxels, images, behav0,
                 text=None, text_embs=None, mask=None, cls_id=None, key_obj_cls=None,
                 is_train=False, is_val=False, num_repeats=3):
        self.is_train = is_train
        self.is_val = is_val
        self.num_repeats = num_repeats
        self.mask = mask
        self.key_obj_cls = key_obj_cls
        self.images = images
        self.cls_id = cls_id
        self.text_embs = text_embs

        self.all_voxels = []
        self.all_images = []
        self.all_masks = []
        self.all_text = []
        self.all_text_embs = []
        self.all_key_obj_cls = []
        self.all_cls_id = []
        self.all_subj_idx = []
        self.all_image_idx = []   # 保存 image index
        self.all_key_obj_text_emb = []   # ✅ 新增


        # print(f"\033[92m mask {len(mask)} \033[0m")

        print(f"\033[92m Loading subjects: {subj_list} \033[0m")

        for s in subj_list:
            print(f"\033[92m Subject {s} \033[0m")
            cur_behavs = behav0[f'subj0{s}']
            cur_voxels = voxels[f'subj0{s}']

            for i, behav in enumerate(tqdm(cur_behavs, desc=f"Processing Subject {s}")):
                image_idx = behav[0, 0].cpu().long().item()
                voxel_idx = behav[0, 5].cpu().long().item()

                image0 = torch.tensor(images[image_idx])
                voxel0 = torch.tensor(cur_voxels[voxel_idx]).unsqueeze(0)  # [1, num_voxels]

                if mask is not None:
                    try:
                        info = key_obj_cls[str(image_idx)]
                        self.all_key_obj_cls.append(info["category"])

                        # ✅ 新增：读 embedding（json 里存的是 list[float]）
                        emb = info.get("embeddings", None)
                        if emb is None:
                            # 如果你还没生成 embeddings，就直接跳过（保持原逻辑）
                            continue
                        self.all_key_obj_text_emb.append(torch.tensor(emb, dtype=torch.float16))  # CPU tensor
                    except:
                        continue
                    self.all_masks.append(mask[image_idx])

                self.all_images.append(image0)
                self.all_text.append(text[image_idx])
                self.all_cls_id.append(cls_id[image_idx])
                self.all_text_embs.append(text_embs[image_idx])
                self.all_subj_idx.append(s)
                self.all_image_idx.append(image_idx)
                self.all_voxels.append(voxel0)

            print(f"\033[92m self.all_images {len(self.all_images)} \033[0m")
            print(f"\033[92m self.all_masks {len(self.all_masks)} \033[0m")
            print(f"\033[92m self.all_key_obj_cls {len(self.all_key_obj_cls)} \033[0m")

            # save_dir = "dataset_debug_vis_after"
            # os.makedirs(save_dir, exist_ok=True)
            #
            # # 每隔500个样本可视化一次，避免太多图
            # for i in range(73000):
            #     if i % 100 == 0:
            #         try:
            #             img = self.all_images[i]
            #             if isinstance(img, torch.Tensor):
            #                 img = img.detach().cpu().numpy()
            #
            #             # --- 确保维度 (H, W, 3)
            #             if img.ndim == 3 and img.shape[0] == 3:
            #                 img = np.transpose(img, (1, 2, 0))  # (3,H,W) → (H,W,3)
            #             img = (img - img.min()) / (img.max() - img.min() + 1e-8)
            #             img = img.astype(np.float32)
            #
            #             # --- mask: 保证 (H, W)
            #             m = self.all_masks[i]
            #             if isinstance(m, torch.Tensor):
            #                 m = m.detach().cpu().numpy()
            #             if m.ndim == 3:
            #                 # 如果mask是 (1,H,W) 或 (H,W,1)
            #                 m = np.squeeze(m)
            #             m = (m > 0).astype(np.float32)
            #
            #             # --- 对齐mask尺寸
            #             if m.shape != img.shape[:2]:
            #                 from PIL import Image
            #                 m = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(
            #                     (img.shape[1], img.shape[0]))) / 255.0
            #
            #             # --- 叠加mask
            #             img_overlay = img.copy()
            #             color = np.array([1.0, 0.0, 0.0])  # 红色
            #             alpha = 0.4
            #             mask3 = np.stack([m] * 3, axis=-1)  # (H,W) → (H,W,3)
            #             img_overlay = (1 - alpha * mask3) * img_overlay + alpha * mask3 * color
            #
            #             text_str = self.all_text[i]
            #             cat = self.all_key_obj_cls[i]
            #
            #             # 绘制一张图：原图 + mask + 文本 + 类别
            #             fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            #             ax.imshow(img_overlay)
            #             ax.axis("off")
            #
            #             text_box = f"Text: {text_str}\nCategory: {cat}\nimage_idx: {i}"
            #             ax.text(
            #                 5, 25, text_box,
            #                 fontsize=10, color="white",
            #                 bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.5')
            #             )
            #
            #             plt.tight_layout()
            #             save_path = os.path.join(save_dir, f"subj{s}_sample{i}_img{i}.png")
            #             plt.savefig(save_path, dpi=150, bbox_inches='tight')
            #             plt.close()
            #         except Exception as e:
            #             continue

        # ---------------- 非训练阶段：只对 voxel 做重复，其他保持 unique ----------------
        if not self.is_train:
            uniq_imgs, uniq_indices = np.unique(self.all_image_idx, return_index=True)
            uniq_indices = sorted(uniq_indices)  # 保持顺序

            new_images, new_text, new_text_embs, new_subj_idx, new_cls_id = [], [], [], [], []
            new_voxels = []
            new_masks, new_key_obj_cls = [], []
            new_key_obj_text_emb = []


            for img in uniq_imgs:
                # 保留 unique image 的唯一副本
                first_idx = np.where(np.array(self.all_image_idx) == img)[0][0]
                new_images.append(self.all_images[first_idx])
                new_text.append(self.all_text[first_idx])
                new_cls_id.append(self.all_cls_id[first_idx])
                new_text_embs.append(self.all_text_embs[first_idx])
                new_subj_idx.append(self.all_subj_idx[first_idx])
                if len(self.all_masks) > 0:
                    new_masks.append(self.all_masks[first_idx])
                    new_key_obj_cls.append(self.all_key_obj_cls[first_idx])
                    if len(self.all_key_obj_text_emb) > 0:
                        new_key_obj_text_emb.append(self.all_key_obj_text_emb[first_idx])

                # voxel 保留 num_repeats 次
                locs = np.where(np.array(self.all_image_idx) == img)[0]
                if len(locs) < self.num_repeats:
                    locs = np.tile(locs, int(np.ceil(self.num_repeats / len(locs))))[:self.num_repeats]
                else:
                    locs = locs[:self.num_repeats]
                voxels_repeats = torch.cat([self.all_voxels[li] for li in locs], dim=0)  # [num_repeats, num_voxels]
                new_voxels.append(voxels_repeats)

            # 覆盖旧数据
            self.all_images = new_images
            self.all_voxels = new_voxels
            self.all_text = new_text
            self.all_cls_id = new_cls_id
            self.all_text_embs = new_text_embs
            self.all_subj_idx = new_subj_idx
            if len(self.all_masks) > 0:
                self.all_masks = new_masks
                self.all_key_obj_cls = new_key_obj_cls
                if len(new_key_obj_text_emb) > 0:
                    self.all_key_obj_text_emb = new_key_obj_text_emb

        self.length = len(self.all_voxels)
        print(f"\033[92m Total samples: {self.length} \033[0m")

        if text is not None:
            self.clip_tokenizer = open_clip.tokenize
            self.captions_tokens = [torch.tensor(self.clip_tokenizer(c)[0], dtype=torch.int64) for c in self.all_text]
            self.max_seq_len = 60

    def pad_tokens(self, item: int):
        tokens = self.captions_tokens[item]
        padding = self.max_seq_len - tokens.shape[0]
        if padding > 0:
            tokens = torch.cat((tokens, torch.zeros(padding, dtype=torch.int64)))
        elif padding < 0:
            tokens = tokens[:self.max_seq_len]
        return tokens

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.is_train and self.all_masks is not None:
            masks = self.all_masks[idx]
            masks[masks > 0] = 1
            cls = self.all_key_obj_cls[idx]
            clip_tokens = self.pad_tokens(idx)
            sample = dict(
                pixel_values=self.all_images[idx],
                voxel=self.all_voxels[idx],     # [num_repeats, num_voxels]
                text=self.all_text_embs[idx],
                cls_label=self.all_cls_id[idx],
                key_obj_masks=masks,
                key_obj_text_embed=self.all_key_obj_text_emb[idx], 
                key_obj_cls=cls,
                clip_tokens=clip_tokens,
                subj_idx=self.all_subj_idx[idx],
            )
        elif self.is_val:
            clip_tokens = self.pad_tokens(idx)
            sample = dict(
                pixel_values=self.all_images[idx],
                voxel=self.all_voxels[idx],     # [num_repeats, num_voxels]
                text=self.all_text_embs[idx],
                cls_label=self.all_cls_id[idx],
                clip_tokens=clip_tokens,
                subj_idx=self.all_subj_idx[idx],
            )
        else:
            sample = dict(
                pixel_values=self.all_images[idx],
                voxel=self.all_voxels[idx],     # [num_repeats, num_voxels]
                text=self.all_text_embs[idx],
                cls_label=self.all_cls_id[idx],
                subj_idx=self.all_subj_idx[idx],
            )
        return sample








class CC2017_Dataset(torch.utils.data.Dataset):
    def __init__(self, voxel, image, text_embs, text=None, mask=None, cls_id=None, key_obj_cls=None, is_train=False, is_val=False, num_classes=51, video_ids=None):
        # 从实际数据推断长度，兼容 CC2017 (4320/1200) 和 HCP (2736/304)
        self.length = len(voxel)
        self.num_classes = num_classes
        # video_ids: list，idx->实际video_id（HCP用）；None表示直接用idx（CC2017）
        self.video_ids = video_ids
        if is_train == True:
            self.mask = mask
            self.key_obj_cls = key_obj_cls
            # 建立 video_id_key -> mask 行索引的映射（HCP mask tensor 只含有数据的视频）
            if mask is not None and key_obj_cls is not None and video_ids is not None:
                # key_obj_cls 的 key 顺序 == mask tensor 的行顺序（find_key_obj.py 按 sorted video_ids 排列）
                self._key_to_mask_row = {k: i for i, k in enumerate(sorted(key_obj_cls.keys(), key=lambda x: int(x)))}
            else:
                self._key_to_mask_row = None
        self.is_train = is_train
        self.is_val = is_val
        self.voxel = voxel
        self.image = image
        self.cls_id = cls_id
        self.text_embs = text_embs

        if text is not None:
            self.text = text
            self.clip_tokenizer = open_clip.tokenize
            self.captions_tokens = []
            for caption in self.text:
                self.captions_tokens.append(torch.tensor(self.clip_tokenizer(caption)[0], dtype=torch.int64))
            self.max_seq_len = 60


    def _idx_to_key(self, idx):
        """将 DataLoader sequential idx 转换为 key_obj_cls/cls_id 的查询 key"""
        if self.video_ids is not None:
            return str(self.video_ids[idx])
        return str(idx)

    def _get_cls_label(self, idx):
        """统一处理 CC2017 (list[dict]) 和 HCP (dict[str, list]) 两种 cls_id 格式，返回 multi-hot [num_classes]"""
        if isinstance(self.cls_id, list):
            entry = self.cls_id[idx]
        else:
            entry = self.cls_id.get(self._idx_to_key(idx), [])
        if isinstance(entry, dict):
            ids = entry.get('category_id', [])
        else:
            ids = entry  # HCP: list of int
        multi_hot = torch.zeros(self.num_classes, dtype=torch.float32)
        for i in ids:
            if 0 <= i < self.num_classes:
                multi_hot[i] = 1.0
        return multi_hot

    def pad_tokens(self, item: int):
        tokens = self.captions_tokens[item]
        padding = self.max_seq_len - tokens.shape[0]
        if padding > 0:
            tokens = torch.cat((tokens, torch.zeros(padding, dtype=torch.int64)))
        elif padding < 0:
            tokens = tokens[:self.max_seq_len]
        return tokens



    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.is_train and self.mask is not None:

            cls_label = self._get_cls_label(idx)

            key = self._idx_to_key(idx)
            if key in self.key_obj_cls:
                mask_row = self._key_to_mask_row[key] if self._key_to_mask_row is not None else idx
                masks = self.mask[mask_row].clone()
                masks[masks > 0] = 1
                cls = self.key_obj_cls[key]['category']
            else:
                # 该视频无 GroundedSAM 结果（空帧/无目标），用零 mask 和空类别
                masks = torch.zeros_like(self.mask[0])
                cls = 'none'

            clip_tokens = self.pad_tokens(idx)
            sample = dict(pixel_values=self.image[idx], voxel=self.voxel[idx],
                          text=self.text_embs[idx], key_obj_masks=masks, key_obj_cls=cls,
                          clip_tokens=clip_tokens, cls_label=cls_label)
        elif self.is_val:
            cls_label = self._get_cls_label(idx)
            clip_tokens = self.pad_tokens(idx)
            sample = dict(pixel_values=self.image[idx], voxel=self.voxel[idx],
                          text=self.text_embs[idx], clip_tokens=clip_tokens, cls_label=cls_label)
        else:
            sample = dict(pixel_values=self.image[idx], voxel=self.voxel[idx],
                          text=self.text_embs[idx])
        return sample

