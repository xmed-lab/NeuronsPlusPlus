import torch
import numpy as np
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2  # bigG embedder from OpenCLIP
import json
from tqdm import tqdm
import os


def gen_captions_embeds(mode, clip_embedder, root_dir):
    """
    为 HCP 数据集生成 CLIP text embeddings
    从 BLIP2 生成的字幕中提取
    """
    # 加载字幕（numpy 格式，由 step6 生成）
    caption_file = f'{root_dir}/GT_{mode}_caption_blip2.npy'

    if not os.path.exists(caption_file):
        print(f"\033[93m 警告: 未找到 {caption_file} \033[0m")
        print(f"请先运行 step6_split_dataset.py 生成字幕文件")
        return

    print(f"\n\033[94m 处理 {mode} set... \033[0m")
    captions = np.load(caption_file, allow_pickle=True)
    print(f"  加载了 {len(captions)} 条字幕")

    all_captions = []
    all_captions_emb = []

    for caption in tqdm(captions, desc=f"  编码 {mode} 字幕"):
        # 确保是字符串
        if isinstance(caption, bytes):
            caption = caption.decode('utf-8')
        caption = str(caption)

        all_captions.append(caption)

        # 生成 CLIP embedding
        _, embedding = clip_embedder(caption)
        embedding = embedding.cpu()
        all_captions_emb.append(embedding[0])

    # 保存字幕文本
    all_captions = np.array(all_captions, dtype=object)
    print(f"  字幕形状: {all_captions.shape}")
    torch.save(all_captions, f'{root_dir}/GT_{mode}_caption_blip2.pt')

    # 保存 embeddings
    all_captions_emb = torch.stack(all_captions_emb)
    print(f"  Embeddings 形状: {all_captions_emb.shape}")
    torch.save(all_captions_emb, f'{root_dir}/GT_{mode}_caption_blip2_emb.pt')

    print(f"\033[92m  ✓ 已保存: \033[0m")
    print(f"    - {root_dir}/GT_{mode}_caption_blip2.pt")
    print(f"    - {root_dir}/GT_{mode}_caption_blip2_emb.pt")


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root_dir = '/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed/blip2_annotation'

    print("="*60)
    print("HCP: 生成 CLIP text embeddings")
    print("="*60)
    print(f"设备: {device}")
    print(f"输出目录: {root_dir}")

    # 加载 CLIP text encoder
    print("\n加载 CLIP 模型...")
    clip_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir="./pretrained_weights"
    )
    clip_embedder.to(device)
    print("✓ CLIP 模型加载完成")

    # 生成 train 和 test 的 embeddings
    gen_captions_embeds("train", clip_embedder, root_dir)
    gen_captions_embeds("test", clip_embedder, root_dir)

    print("\n" + "="*60)
    print("完成！")
    print("="*60)
