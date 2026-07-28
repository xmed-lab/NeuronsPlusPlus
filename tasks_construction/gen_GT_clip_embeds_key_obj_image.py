import json
import torch
from tqdm import tqdm
from generative_models.sgm.modules.encoders.modules import FrozenOpenCLIPEmbedder2


@torch.no_grad()
def main():
    root_dir = "/mnt/afs/250010218/HN_Projs/DATASETS/NSD"
    json_path = f"{root_dir}/masks/key_objects_info.json"
    out_path  = f"{root_dir}/masks/key_objects_info_with_emb.json"
    weights_dir = "/mnt/afs/250010218/HN_Projs/NeuronsV2/pretrained_weights"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --------------------------------------------------
    # load json
    # --------------------------------------------------
    with open(json_path, "r") as f:
        keyobj_info = json.load(f)

    # 收集所有 category（按 id 顺序，方便 debug）
    ids = sorted(keyobj_info.keys(), key=lambda x: int(x))
    texts = [keyobj_info[i]["category"] for i in ids]

    print("Total key objects:", len(texts))
    print("Example:", texts[:5])

    # --------------------------------------------------
    # CLIP text encoder
    # --------------------------------------------------
    clip_embedder = FrozenOpenCLIPEmbedder2(
        arch="ViT-bigG-14",
        version="laion2b_s39b_b160k",
        layer="last",
        legacy=False,
        always_return_pooled=True,
        cache_dir=weights_dir
    ).to(device)
    clip_embedder.eval()

    # --------------------------------------------------
    # encode (逐条，最稳；如果你确认支持 batch[str]，可以改成 batch)
    # --------------------------------------------------
    for i, text in tqdm(zip(ids, texts), total=len(texts)):
        _, emb = clip_embedder(text)          # emb: [1, D]
        emb = emb[0].detach().cpu().half()    # fp16 + CPU
        keyobj_info[i]["embeddings"] = emb.tolist()

    # --------------------------------------------------
    # save
    # --------------------------------------------------
    with open(out_path, "w") as f:
        json.dump(keyobj_info, f)

    print(f"Saved with embeddings -> {out_path}")


if __name__ == "__main__":
    main()
