import os
import json
from tqdm import tqdm

# mask json 文件所在目录
mask_json_dir = "/suanfs/usrhome/hnwang/Datasets/NSD/masks/COCO_73k_blip2_caption_mask"

# 保存合并后的总 json 文件
output_json_path = "/suanfs/usrhome/hnwang/Datasets/NSD/masks/all_masks_combined.json"

combined_data = {}

# 遍历目录下所有 json 文件
for json_file in tqdm(os.listdir(mask_json_dir)):
    if not json_file.endswith(".json"):
        continue

    json_path = os.path.join(mask_json_dir, json_file)
    with open(json_path, "r") as f:
        data = json.load(f)

    # 获取 mask_id，例如 mask_16810.json -> mask_16810
    mask_id = os.path.splitext(json_file)[0]
    combined_data[mask_id] = data

# 保存合并后的总 json
with open(output_json_path, "w") as f:
    json.dump(combined_data, f, indent=4)

print(f"Saved combined JSON to {output_json_path}, total masks: {len(combined_data)}")
