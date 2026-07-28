# -*- coding: utf-8 -*-
# @Time    : 2025/3/16 21:52
# @Author  : Haonan Wang
# @File    : download_data.py
# @Software: PyCharm

import os
from huggingface_hub import snapshot_download


snapshot_download(
    repo_id="McGregorW/NSD",
    repo_type="dataset",
    local_dir="/mnt/afs/250010218/HN_Projs/DATASETS/NSD",
    local_dir_use_symlinks=False,
    token = os.environ.get("HF_TOKEN"),
    #allow_patterns=["masks/*", "qwen_annotation/*"],
)