"""Detrend CC2017 runs, average repetitions and select 4,500 surface vertices."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import data_root, dataset_dir

N_VERTICES = 59412


def amri_sig_detrend(its, polyorder):
    import numpy as np

    t = np.linspace(0, 1, len(its))
    trend_line = np.polyval(np.polyfit(t, its, max(0, polyorder)), t)
    return its - trend_line, trend_line


def zscore_normalize(matrix):
    import numpy as np

    return (matrix - np.mean(matrix, axis=0)) / np.std(matrix, axis=0)


def read_run(path, first_tr):
    import nibabel as nib
    import numpy as np

    fmri = nib.load(path).get_fdata()[first_tr:first_tr + 240, :N_VERTICES]
    if fmri.shape != (240, N_VERTICES):
        raise ValueError(f"Expected 240 TRs and {N_VERTICES} vertices in {path}")
    detrended = np.zeros_like(fmri)
    for index in range(N_VERTICES):
        detrended[:, index], _ = amri_sig_detrend(fmri[:, index], polyorder=4)
    return zscore_normalize(detrended)


def intra_subj_corr(subj_ID, seg_ID, root=None):
    import numpy as np

    if root is None:
        root = dataset_dir("cc2017") / "fMRI_in_fslr"
    raw = root / f"sub0{subj_ID}" / "Train" / "voxels"
    session1 = np.load(raw / f"seg{seg_ID}_1.npy")
    session2 = np.load(raw / f"seg{seg_ID}_2.npy")
    corr = np.zeros(N_VERTICES)
    for j in range(N_VERTICES):
        corr[j] = np.corrcoef(session1[:, j], session2[:, j])[0, 1]
    return 0.5 * np.log((1 + corr) / (1 - corr))


def min_indices(arr, num):
    return sorted(range(len(arr)), key=lambda x: arr[x])[:num]


def visual_activate_mask(subj_ID, n=None, root=None):
    import numpy as np
    from scipy import stats
    from statsmodels.stats.multitest import multipletests

    if root is None:
        root = dataset_dir("cc2017") / "fMRI_in_fslr"
    all_segments = np.array([intra_subj_corr(subj_ID, seg, root) for seg in range(1, 19)])
    p_values = np.zeros(N_VERTICES)
    for j in range(N_VERTICES):
        _, p_values[j] = stats.ttest_1samp(all_segments[:, j], 0)
    _, adjusted, _, _ = multipletests(p_values, alpha=0.01, method="bonferroni")
    mask = np.zeros(N_VERTICES)
    mask[min_indices(adjusted, n)] = 1
    output = root / f"sub0{subj_ID}" / "activated_mask"
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "mask_correct.npy", mask)
    return mask


def prepare_subject(subj, source, root):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from tqdm import tqdm

    target = root / f"sub0{subj}"
    raw = target / "Train" / "voxels"
    raw.mkdir(parents=True, exist_ok=True)
    for split in ("Train", "Test"):
        (target / split / "voxels_avg").mkdir(parents=True, exist_ok=True)

    for seg in tqdm(range(1, 19), desc="Train"):
        directory = source / f"seg{seg}" / "cifti"
        runs = []
        for rep in (1, 2):
            stem = f"seg{seg}_{rep}"
            run = read_run(directory / f"{stem}_Atlas.dtseries.nii", first_tr=1)
            np.save(raw / f"{stem}.npy", run)
            runs.append(run)
        np.save(target / "Train" / "voxels_avg" / f"seg{seg}.npy", (runs[0] + runs[1]) / 2)

    for seg in tqdm(range(1, 6), desc="Test"):
        directory = source / f"test{seg}" / "cifti"
        # Test segment 1 uses a different offset. S3 lacks repetition 9 of segment 2.
        runs = [
            read_run(directory / f"test{seg}_{rep}_Atlas.dtseries.nii", 1 if seg == 1 else 2)
            for rep in range(1, 11)
            if (subj, seg, rep) != (3, 2, 9)
        ]
        np.save(target / "Test" / "voxels_avg" / f"test{seg}.npy", np.mean(runs, axis=0))

    vertices = np.nonzero(visual_activate_mask(subj, 4500, root))[0]
    for split, prefix, count, suffix in (("Train", "seg", 18, "trn"), ("Test", "test", 5, "test")):
        directory = target / split / "voxels_avg"
        data = np.concatenate([
            np.load(directory / f"{prefix}{i}.npy")[:, vertices] for i in range(1, count + 1)
        ])
        # Preserve the reference script's independent scaling and legacy directory name.
        output = target / split / "activated_voxels_PCA"
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / f"masked4500_{suffix}_data.npy", StandardScaler().fit_transform(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=data_root() / "CC2017_Purdue")
    parser.add_argument("--data-root", type=Path, default=dataset_dir("cc2017"))
    parser.add_argument("--subj", type=int, choices=[1, 2, 3], help="Default: all three subjects.")
    args = parser.parse_args()
    for subj in ([args.subj] if args.subj else [1, 2, 3]):
        source = args.raw_root / f"Subject0{subj}" / "video_fmri_dataset" / f"subject{subj}" / "fmri"
        if not source.is_dir():
            parser.error(f"Missing CC2017 fMRI directory: {source}")
        prepare_subject(subj, source, args.data_root / "fMRI_in_fslr")


if __name__ == "__main__":
    main()
