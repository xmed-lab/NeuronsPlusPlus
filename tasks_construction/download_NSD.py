import os
from huggingface_hub import snapshot_download

repo_id = "pscotti/mindeyev2"
branch = "main"

local_dir = "/mnt/afs/250010218/HN_Projs/DATASETS/NSD"

exclude_dirs = ["train_logs", "evals"]
exclude_files = ["human_trials_mindeye2.ipynb", "subj01_annots.npy", "shared1000.npy"]

include_specific_files = [
    "evals/all_images.pt",
    "evals/all_captions.pt",
    "evals/all_git_generated_captions.pt",
]

# ✅ 关键点：allow_patterns 里写想要的内容
# 1) 全部文件
# 2) 但是排除 evals/ 和 train_logs/
# 3) 再把 evals 下的特定文件加回 allow
allow_patterns = ["**"] + include_specific_files

# ✅ 排除目录 + 排除文件
ignore_patterns = (
    [f"{d}/**" for d in exclude_dirs] +   # train_logs/**, evals/**
    exclude_files                          # 精确排除文件
)

# ✅ 但是由于 allow_patterns 里显式写了 include_specific_files
#    它们会被允许下载，即使 ignore_patterns 包含 evals/**
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    revision=branch,
    local_dir=local_dir,
    local_dir_use_symlinks=False,   # 集群通常建议 False，避免软链接问题
    allow_patterns=allow_patterns,
    ignore_patterns=ignore_patterns,
    resume_download=True,
)

print("Done.")
