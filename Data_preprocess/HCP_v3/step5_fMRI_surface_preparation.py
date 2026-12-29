"""Prepare HCP surface fMRI using a private mapping from project to local IDs."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import data_root, dataset_dir

movie_dirs = {1: 'AP', 2: 'PA', 3: 'PA', 4: 'AP'}
movie_ids    = [1, 2, 3, 4]
n_vertices   = 59412               # fsLR 32k 皮层顶点数
polyorder    = 4                   # 多项式去趋势阶数
hrf_delay    = 4                   # 血流动力学延迟（TR，HCP 7T TR≈1s）
alpha        = 0.01                # Bonferroni 校正阈值
segment_size = 150                 # 每个子段的 clip 数（用于 t-test 样本量）
top_n        = 12000               # fallback：若显著 voxel 过少则取 top-N；None 表示纯 Bonferroni

# ─────────────────────────── 工具函数 ───────────────────────────
def load_subject_map(path):
    """Validate private folder names without including them in error messages."""
    try:
        mapping = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("Provide a readable private JSON file with --subject-map.") from None
    if not isinstance(mapping, dict) or not mapping or not set(mapping) <= {"1", "2", "3"}:
        raise ValueError("Use project subject keys 1, 2 and/or 3 in the subject map.")
    if any(not isinstance(v, str) or not v.replace("_", "").replace("-", "").isalnum() for v in mapping.values()):
        raise ValueError("Supply a local folder ID (letters, digits, underscores or hyphens) for each project subject.")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Subject folder IDs must be distinct.")
    return mapping


def amri_sig_detrend(its, polyorder):
    """多项式去趋势（复用 CC2017 step4 逻辑）"""
    import numpy as np

    nt = len(its)
    t = np.linspace(0, 1, nt)
    trend_line = np.polyval(np.polyfit(t, its, polyorder), t)
    return its - trend_line

def zscore_normalize(matrix):
    """逐 voxel z-score 标准化（沿时间轴）"""
    import numpy as np

    mean = np.mean(matrix, axis=0)
    std  = np.std(matrix, axis=0)
    std[std == 0] = 1.0
    return (matrix - mean) / std

def get_tr_indices(clips_dict, movie_id, hrf_delay):
    """
    根据 clip_times_24 计算有效 TR 索引（加 HRF 延迟）。
    clip_times 以 24fps 帧号存储，HCP 7T TR≈1s，故除以 24 转为秒/TR。
    """
    import numpy as np

    solid_clips = clips_dict[str(movie_id)]
    tr_indices = []
    for c in range(len(solid_clips)):
        start = int(solid_clips[c, 0] / 24) + hrf_delay
        end   = int(solid_clips[c, 1] / 24) + hrf_delay
        tr_indices.append(np.arange(start, end).astype(int))
    return np.array(list(itertools.chain(*tr_indices)))

def vectorized_pearson(X, Y):
    """
    向量化 Pearson 相关，同时计算所有 voxel。
    X, Y: [T, V]，返回 [V]
    """
    import numpy as np

    X_c = X - X.mean(axis=0)
    Y_c = Y - Y.mean(axis=0)
    num = (X_c * Y_c).sum(axis=0)
    den = np.sqrt((X_c ** 2).sum(axis=0) * (Y_c ** 2).sum(axis=0))
    den[den == 0] = np.nan
    return num / den

# ─────────────────────────── Phase 1: 加载与预处理 ───────────────────────────
def preprocess_movie(subj, movie_id, clips_dict, prep_dir, raw_root=None):
    """
    加载单部电影的 CIFTI，在完整 run 上做 detrend + z-score，
    再按 clip boundary 提取有效 TR。
    返回 [num_clips, n_vertices] 的 numpy 数组，以及奇偶分半的两个子数组。
    """
    import nibabel as nib
    import numpy as np
    from tqdm import tqdm

    raw_root = data_root() / "HCP" if raw_root is None else raw_root
    run = f"tfMRI_MOVIE{movie_id}_7T_{movie_dirs[movie_id]}"
    path = (raw_root / subj / "MNINonLinear" / "Results" / run
            / f"{run}_Atlas_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii")
    # Nibabel errors can include the source filename and local identifier.
    try:
        raw = nib.load(path).get_fdata()[:, :n_vertices].astype(np.float32)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError):
        raise RuntimeError(
            f"Cannot read movie {movie_id} CIFTI. Check --raw-root and --subject-map."
        ) from None
    T = raw.shape[0]

    # 在完整连续 run 上做 detrend（clip 提取后 TR 不连续，不能再 detrend）
    print(f'  去趋势 (order={polyorder})...')
    t = np.linspace(0, 1, T)
    detrended = np.zeros_like(raw)
    for v in tqdm(range(n_vertices), leave=False):
        trend = np.polyval(np.polyfit(t, raw[:, v], polyorder), t)
        detrended[:, v] = raw[:, v] - trend

    detrended = zscore_normalize(detrended)

    # 按 clip boundary 提取有效 TR
    tr_idx = get_tr_indices(clips_dict, movie_id, hrf_delay)
    tr_idx = tr_idx[tr_idx < T]           # 防止索引越界
    extracted = detrended[tr_idx, :]       # [num_clips, V]

    # 奇偶 clip 分半（用于 voxel-wise correlation）
    even_clips = extracted[0::2, :]        # 偶数 clip
    odd_clips  = extracted[1::2, :]        # 奇数 clip
    # 对齐长度（clip 总数可能为奇数）
    min_len = min(len(even_clips), len(odd_clips))
    even_clips = even_clips[:min_len, :]
    odd_clips  = odd_clips[:min_len, :]

    save_path = os.path.join(prep_dir, f'movie{movie_id}.npy')
    np.save(save_path, extracted)
    print(f'  Saved movie {movie_id}, shape={extracted.shape}')
    return extracted, even_clips, odd_clips

# ─────────────────────────── Phase 3: 统计筛选 ───────────────────────────
def compute_activated_mask(all_even, all_odd, subj_out_dir):
    """
    按 segment_size 切分子段，计算奇偶 clip 间的 voxel-wise correlation →
    Fisher z → one-sample t-test → Bonferroni mask。
    all_even, all_odd: [total_half_clips, V]
    """
    import numpy as np
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    from tqdm import tqdm

    n_clips_total = all_even.shape[0]
    z_scores_list = []

    starts = list(range(0, n_clips_total, segment_size))
    print(f'  共 {len(starts)} 个子段（segment_size={segment_size}）')

    for s in tqdm(starts, desc='  计算子段 correlation'):
        even_seg = all_even[s: s + segment_size, :]
        odd_seg  = all_odd[s: s + segment_size, :]
        if even_seg.shape[0] < 5:          # 子段太短，跳过
            continue
        r = vectorized_pearson(even_seg, odd_seg)
        r = np.clip(r, -0.9999, 0.9999)   # 避免 Fisher z 出现 inf
        z = 0.5 * np.log((1 + r) / (1 - r))
        z_scores_list.append(z)

    all_z = np.array(z_scores_list)        # [num_segments, V]
    print(f'  z-score 矩阵 shape: {all_z.shape}')

    # one-sample t-test per voxel（H0: z=0）
    p_values = np.ones(n_vertices)
    for j in range(n_vertices):
        col = all_z[:, j]
        valid = col[~np.isnan(col)]
        if len(valid) >= 2:
            _, p = stats.ttest_1samp(valid, 0)
            p_values[j] = p if not np.isnan(p) else 1.0

    # Bonferroni 校正
    rejected, adjusted_p, _, _ = multipletests(p_values, alpha=alpha, method='bonferroni')
    n_sig = int(rejected.sum())
    print(f'  Bonferroni (alpha={alpha}) 显著 voxel 数: {n_sig}')

    # fallback: top-N
    if top_n is not None and n_sig < top_n:
        print(f'  显著 voxel 不足 {top_n}，改用 top-{top_n}')
        sorted_idx = np.argsort(adjusted_p)[:top_n]
        mask = np.zeros(n_vertices, dtype=bool)
        mask[sorted_idx] = True
    else:
        mask = rejected

    mask_path = os.path.join(subj_out_dir, 'activated_mask.npy')
    np.save(mask_path, mask)
    print(f'  Saved mask with {mask.sum()} active voxels.')
    return mask

# ─────────────────────────── 主流程 ───────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=dataset_dir("hcp"))
    parser.add_argument("--raw-root", type=Path, default=data_root() / "HCP")
    parser.add_argument("--clip-times", type=Path, default=Path(__file__).with_name("clip_times_24.npy"),
                        help="Trusted HCP frame ranges (NumPy object file).")
    parser.add_argument("--subject-map", type=Path, default=os.getenv("NPP_HCP_SUBJECT_MAP"),
                        help="Private JSON mapping project IDs to local folders. "
                             "Default: hcp_subjects.local.json under --data-root.")
    args = parser.parse_args()
    try:
        mapping = load_subject_map(args.subject_map or args.data_root / "hcp_subjects.local.json")
    except ValueError as exc:
        parser.error(str(exc))
    if not args.raw_root.is_dir():
        parser.error("Missing HCP raw dataset directory. Check --raw-root.")

    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler

    clips_dict = np.load(args.clip_times, allow_pickle=True).item()
    for key, local_id in sorted(mapping.items()):
        subj = f"subj0{key}"
        print(f"Processing {subj}")
        subj_out_dir = args.data_root / subj
        prep_dir = os.path.join(subj_out_dir, 'preprocessed')
        os.makedirs(prep_dir, exist_ok=True)

        # Phase 1: 预处理，同时收集奇偶分半数据
        all_movies = []
        all_even   = []
        all_odd    = []
        for mid in movie_ids:
            print(f'\n--- Movie {mid} ---')
            extracted, even_clips, odd_clips = preprocess_movie(
                local_id, mid, clips_dict, prep_dir, args.raw_root
            )
            all_movies.append(extracted)
            all_even.append(even_clips)
            all_odd.append(odd_clips)

        # Phase 3: 统计筛选（用奇偶分半相关）
        print('\n--- 计算激活 mask ---')
        concat_even = np.concatenate(all_even, axis=0)
        concat_odd  = np.concatenate(all_odd,  axis=0)
        mask = compute_activated_mask(concat_even, concat_odd, subj_out_dir)
        mask_idx = np.nonzero(mask)[0]

        # Phase 4: 应用 mask + StandardScaler + 输出
        print('\n--- 应用 mask 并保存 ---')
        all_data = np.concatenate(all_movies, axis=0)  # [3040, V]
        data_masked = all_data[:, mask_idx]             # [3040, num_activated]

        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_masked).astype(np.float32)

        # 保存原始顺序 [3040, num_activated]
        out_path = os.path.join(subj_out_dir, f'{subj}_train_fmri.pt')
        torch.save(torch.tensor(data_scaled), out_path)
        print(f'  Saved {subj} fMRI, shape={data_scaled.shape}')

if __name__ == '__main__':
    main()
