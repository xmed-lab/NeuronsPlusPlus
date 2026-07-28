import torch
import numpy as np
from PIL import Image
import os
from tqdm import tqdm

"""
HCP v3: 将所有视频帧加载为 tensor
生成 GT_all_frames.pt，供 step6 划分使用
"""

# 配置
NUM_VIDEOS = 3040
NUM_FRAMES = 8
FRAME_NAMES = [
    '0000000.jpg', '0000003.jpg', '0000006.jpg', '0000009.jpg',
    '0000012.jpg', '0000015.jpg', '0000018.jpg', '0000021.jpg',
]
FRAMES_ROOT = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/video_frames_new/'
OUTPUT_PATH = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/GT_all_frames.pt'

print("="*60)
print("HCP v3: 加载所有视频帧为 tensor")
print("="*60)
print(f"视频数: {NUM_VIDEOS}")
print(f"每视频帧数: {NUM_FRAMES}")
print(f"目标形状: [{NUM_VIDEOS}, {NUM_FRAMES}, 3, 224, 224]")
print("="*60)

# 初始化 tensor
all_frames = torch.zeros(NUM_VIDEOS, NUM_FRAMES, 3, 224, 224, dtype=torch.float32)

# 加载所有帧
for vid in tqdm(range(NUM_VIDEOS), desc="加载视频"):
    video_dir = os.path.join(FRAMES_ROOT, f'video{vid + 1}_frames')

    for fid, fname in enumerate(FRAME_NAMES):
        frame_path = os.path.join(video_dir, fname)

        if not os.path.exists(frame_path):
            print(f"\n警告: 缺失帧 {frame_path}")
            continue

        # 加载图片
        img = Image.open(frame_path).convert('RGB')

        # Resize 到 224x224（如果不是的话）
        if img.size != (224, 224):
            img = img.resize((224, 224), Image.BILINEAR)

        # 转为 numpy 并归一化到 [0, 1]
        img_np = np.array(img).astype(np.float32) / 255.0

        # 转为 tensor: [H, W, C] -> [C, H, W]
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)

        all_frames[vid, fid] = img_tensor

print(f"\n最终形状: {all_frames.shape}")
print(f"数据范围: [{all_frames.min():.3f}, {all_frames.max():.3f}]")
print(f"数据类型: {all_frames.dtype}")

# 保存
print(f"\n保存至: {OUTPUT_PATH}")
torch.save(all_frames, OUTPUT_PATH)

print("\n✓ 完成！现在可以运行 step6_split_dataset.py 进行划分")
