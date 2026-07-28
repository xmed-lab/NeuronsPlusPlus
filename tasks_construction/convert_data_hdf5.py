import torch
import h5py
import numpy as np


# mode = "train"
mode = "test"

subj = 1

pt_path = f"/suanfs/usrhome/hnwang/NeuronsV2/cc2017_dataset/fmri/subject{subj}_{mode}_fmri.pt"   # 你的原始 .pt 文件
h5_path = f"/suanfs/usrhome/hnwang/NeuronsV2/cc2017_dataset/fmri/subject{subj}_{mode}_fmri.h5"   # 输出 HDF5 文件

print(f"Loading {pt_path} ...")
data = torch.load(pt_path, map_location="cpu")

# 如果是 Tensor，先转 numpy
if isinstance(data, torch.Tensor):
    data = data.numpy()

# 写入 HDF5，开启压缩 + 分块
print(f"Saving to {h5_path} ...")
with h5py.File(h5_path, "w") as f:
    f.create_dataset(
        "fmri",
        data=data,
        compression="gzip",   # 压缩
        chunks=True           # 开启分块存储，支持按需读取
    )

print("✅ Done!")
