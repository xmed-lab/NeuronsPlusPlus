from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="gongzx/cc2017_dataset",
    repo_type="dataset",
    local_dir="./cc2017_dataset",
    local_dir_use_symlinks=False
)

# snapshot_download(
#     repo_id="McGregorW/NEURONS",
#     repo_type="model",
#     local_dir="./cc2017_dataset",
#     local_dir_use_symlinks=False,
#     ignore_patterns=[
#         "*/exp_neurons/*",   # 任意层级下的 /EXP/
#     ],
# )