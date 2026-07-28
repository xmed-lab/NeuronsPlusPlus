import numpy as np
import json
import os
import shutil
import torch
from tqdm import tqdm

"""
HCP v3 数据集划分
将 3040 个视频 clip 划分为 train (~90%) 和 test (~10%)
并生成对应的所有数据子集（fMRI、视频帧、字幕、mask 等）

划分来源（按优先级）：
  1. group-aware 干净划分 hcp_train_test_split_groupaware.json
     （由 step6b_group_aware_split.py 生成，按影片分组 + 时间块 + embargo，
      消除随机划分导致的时间泄漏）。这是当前默认使用的划分。
  2. 若上述文件不存在，回退到旧的随机打乱划分（已知存在严重时间泄漏，
      仅为向后兼容保留，不建议使用）。
"""

# 配置
NUM_VIDEOS = 3040
NUM_FRAMES = 8
TEST_RATIO = 0.1
RANDOM_SEED = 42
DATA_ROOT = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed'
MASK_ROOT = f'{DATA_ROOT}/masks'

# 是否允许回退到旧随机划分（默认 False：强制使用 group-aware 划分以避免泄漏）
ALLOW_RANDOM_FALLBACK = False

print("="*60)
print("HCP v3 数据集划分")
print("="*60)


def load_split_ids():
    """优先加载 group-aware 干净划分；否则按配置回退到随机划分。"""
    groupaware_json = os.path.join(DATA_ROOT, 'hcp_train_test_split_groupaware.json')
    if os.path.exists(groupaware_json):
        with open(groupaware_json) as f:
            sp = json.load(f)
        train_ids = sorted(sp['train'])
        test_ids = sorted(sp['test'])
        print(f"\n✓ 使用 group-aware 干净划分: {groupaware_json}")
        print(f"  method={sp.get('method')}  block_sec={sp.get('block_sec')}  "
              f"embargo_sec={sp.get('embargo_sec')}  "
              f"dropped={sp.get('num_embargoed_dropped')}")
        return train_ids, test_ids, sp

    if not ALLOW_RANDOM_FALLBACK:
        raise FileNotFoundError(
            f"未找到 group-aware 划分文件:\n  {groupaware_json}\n"
            "请先运行 step6b_group_aware_split.py 生成无泄漏划分，例如:\n"
            f"  python {os.path.join(os.path.dirname(__file__), 'step6b_group_aware_split.py')} "
            f"--data-root {DATA_ROOT}\n"
            "（如确需使用旧的随机划分，把 ALLOW_RANDOM_FALLBACK 设为 True，"
            "但注意该划分存在严重时间泄漏。）"
        )

    # ---- 回退：旧的随机打乱划分（存在时间泄漏，不推荐）----
    print("\n⚠ 未找到 group-aware 划分，回退到随机打乱划分（存在时间泄漏！）")
    np.random.seed(RANDOM_SEED)
    all_video_ids = np.arange(NUM_VIDEOS)
    np.random.shuffle(all_video_ids)
    num_test = int(NUM_VIDEOS * TEST_RATIO)
    test_ids = sorted(all_video_ids[:num_test].tolist())
    train_ids = sorted(all_video_ids[num_test:].tolist())
    sp = {"train": train_ids, "test": test_ids,
          "num_train": len(train_ids), "num_test": len(test_ids),
          "random_seed": RANDOM_SEED, "test_ratio": TEST_RATIO,
          "method": "random_shuffle_LEAKY"}
    return train_ids, test_ids, sp


train_ids, test_ids, split_dict = load_split_ids()

print(f"\n总视频数: {NUM_VIDEOS}")
print(f"Train set: {len(train_ids)} 个视频 ({len(train_ids)/NUM_VIDEOS*100:.1f}%)")
print(f"Test set: {len(test_ids)} 个视频 ({len(test_ids)/NUM_VIDEOS*100:.1f}%)")
print(f"Train IDs 范围: {min(train_ids)} - {max(train_ids)}")
print(f"Test IDs 范围: {min(test_ids)} - {max(test_ids)}")

# 保存划分信息（记录实际使用的划分，便于复现）
output_path = os.path.join(DATA_ROOT, 'hcp_train_test_split_used.json')
with open(output_path, 'w') as f:
    json.dump(split_dict, f, indent=2)
print(f"\n✓ 已保存实际使用的划分: {output_path}")

# 保存 numpy 数组
np.save(os.path.join(DATA_ROOT, 'hcp_train_ids.npy'), np.array(train_ids))
np.save(os.path.join(DATA_ROOT, 'hcp_test_ids.npy'), np.array(test_ids))
print(f"✓ 已保存 numpy 数组: hcp_train_ids.npy, hcp_test_ids.npy")

# ========== 1. 划分 fMRI 数据 ==========
print("\n" + "="*60)
print("1. 划分 fMRI 数据")
print("="*60)

# HCP 被试 ID 映射
subject_mapping = {
    1: '100610',
    2: '102816',
    3: '104416'
}

for subj_idx, hcp_id in subject_mapping.items():
    # step5 生成的文件在子目录下
    fmri_file = f'{DATA_ROOT}/{hcp_id}/{hcp_id}_train_fmri.pt'

    if not os.path.exists(fmri_file):
        print(f"  警告: 未找到 {fmri_file}，跳过")
        continue

    print(f"\n  处理 subject {subj_idx} (HCP ID: {hcp_id})...")
    # 加载完整 fMRI 数据（step5 生成的是全部 3040 个 clip）
    fmri_all = torch.load(fmri_file, map_location='cpu')
    print(f"    原始形状: {fmri_all.shape}")

    # 划分
    fmri_train = fmri_all[train_ids]
    fmri_test = fmri_all[test_ids]

    # 保存到根目录，使用 subj0X 命名（与训练脚本一致）
    torch.save(fmri_train, f'{DATA_ROOT}/subj0{subj_idx}_train_fmri.pt')
    torch.save(fmri_test, f'{DATA_ROOT}/subj0{subj_idx}_test_fmri.pt')
    print(f"    ✓ Train: {fmri_train.shape} -> subj0{subj_idx}_train_fmri.pt")
    print(f"    ✓ Test: {fmri_test.shape} -> subj0{subj_idx}_test_fmri.pt")

# ========== 2. 划分视频帧数据 ==========
print("\n" + "="*60)
print("2. 划分视频帧数据")
print("="*60)

# 检查是否有预加载的帧数据（类似 CC2017 的 GT_train_3fps.pt）
# 如果没有，需要从 video_frames_new 目录加载
frames_file = f'{DATA_ROOT}/GT_all_frames.pt'
if os.path.exists(frames_file):
    print(f"\n  加载预处理的帧数据: {frames_file}")
    frames_all = torch.load(frames_file, map_location='cpu')
    print(f"    原始形状: {frames_all.shape}")

    frames_train = frames_all[train_ids]
    frames_test = frames_all[test_ids]

    torch.save(frames_train, f'{DATA_ROOT}/GT_train_3fps.pt')
    torch.save(frames_test, f'{DATA_ROOT}/GT_test_3fps.pt')
    print(f"    ✓ Train: {frames_train.shape} -> GT_train_3fps.pt")
    print(f"    ✓ Test: {frames_test.shape} -> GT_test_3fps.pt")
else:
    print(f"\n  警告: 未找到 {frames_file}")
    print(f"  需要先运行预处理脚本将帧加载为 tensor")
    print(f"  或者修改训练脚本支持动态加载帧")

# ========== 3. 划分字幕数据 ==========
print("\n" + "="*60)
print("3. 划分字幕数据")
print("="*60)

caption_h5 = f'{DATA_ROOT}/Video_Captions.h5'
if os.path.exists(caption_h5):
    print(f"\n  加载字幕: {caption_h5}")
    import h5py
    with h5py.File(caption_h5, 'r') as f:
        captions_all = [c.decode('utf-8') if isinstance(c, bytes) else str(c)
                       for c in f['Captions'][:]]

    captions_train = [captions_all[i] for i in train_ids]
    captions_test = [captions_all[i] for i in test_ids]

    # 保存为 numpy 数组（与 CC2017 格式一致）
    os.makedirs(f'{DATA_ROOT}/blip2_annotation', exist_ok=True)
    np.save(f'{DATA_ROOT}/blip2_annotation/GT_train_caption_blip2.npy',
            np.array(captions_train, dtype=object))
    np.save(f'{DATA_ROOT}/blip2_annotation/GT_test_caption_blip2.npy',
            np.array(captions_test, dtype=object))
    print(f"    ✓ Train: {len(captions_train)} captions -> blip2_annotation/GT_train_caption_blip2.npy")
    print(f"    ✓ Test: {len(captions_test)} captions -> blip2_annotation/GT_test_caption_blip2.npy")

    # TODO: 需要运行 CLIP 编码生成 embedding（类似 gen_GT_clip_embeds.py）
    print(f"\n    注意: 还需要运行 gen_GT_clip_embeds.py 生成 CLIP embeddings")
else:
    print(f"\n  警告: 未找到 {caption_h5}")

# ========== 4. 划分 mask 数据 ==========
print("\n" + "="*60)
print("4. 划分 mask 数据")
print("="*60)

source_json_path = f'{MASK_ROOT}/mask_cls_hcp/mask_cls_dict_hcp.json'
if not os.path.exists(source_json_path):
    print(f"\n  警告: 未找到 {source_json_path}")
    print(f"  请先运行 GroundedSAM 批量分割生成 mask 数据")
else:
    with open(source_json_path) as f:
        all_masks_json = json.load(f)

    source_mask_dir = f'{MASK_ROOT}/mask_cls_hcp/'

    # 为 train 和 test 创建子目录和 JSON
    for mode_name, video_ids in [('train', train_ids), ('test', test_ids)]:
        print(f"\n  处理 {mode_name} set...")

        # 创建目标目录
        target_mask_dir = f'{MASK_ROOT}/mask_cls_hcp_{mode_name}/'
        os.makedirs(target_mask_dir, exist_ok=True)

        # 筛选当前 mode 的 JSON 条目
        mode_json = {}
        mask_count = 0

        for vid in tqdm(video_ids, desc=f"    链接 {mode_name} masks"):
            # 遍历该视频的所有帧（0-7）
            for fid in range(NUM_FRAMES):
                mask_key = f"mask_{vid}_f{fid}"

                if mask_key in all_masks_json:
                    mode_json[mask_key] = all_masks_json[mask_key]

                    # 为该帧的所有 mask PNG 创建软链接
                    label_dict = all_masks_json[mask_key]
                    for label_idx in label_dict.keys():
                        source_png = f'{source_mask_dir}/mask_{vid}_f{fid}_{label_idx}.png'
                        target_png = f'{target_mask_dir}/mask_{vid}_f{fid}_{label_idx}.png'

                        if os.path.exists(source_png):
                            # 如果目标已存在，先删除
                            if os.path.exists(target_png):
                                os.remove(target_png)
                            # 创建软链接（节省空间）
                            os.symlink(source_png, target_png)
                            mask_count += 1

        # 保存 JSON
        target_json_path = f'{MASK_ROOT}/mask_cls_dict_hcp_{mode_name}.json'
        with open(target_json_path, 'w') as f:
            json.dump(mode_json, f, indent=2)

        print(f"    ✓ JSON: {target_json_path} ({len(mode_json)} 条记录)")
        print(f"    ✓ Masks: {target_mask_dir} ({mask_count} 个文件)")

print("\n" + "="*60)
print("完成！")
print("="*60)
print("\n后续步骤:")
print("  1. 运行 gen_GT_clip_embeds.py 生成字幕的 CLIP embeddings")
print("  2. 运行 find_key_obj.py 处理 key objects:")
print("     python find_key_obj.py --dataset hcp --mode train")
print("     python find_key_obj.py --dataset hcp --mode test")
print("  3. 如果需要类别标签，运行对应的标注脚本")


