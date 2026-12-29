"""Measure within-movie temporal distance between HCP training and test clips.

By default, inspect hcp_train_test_split_used.json in the preprocessed
directory. Pass --split-json to inspect the step6b split before slicing.
Use --legacy-random only for a comparison with the earlier random split.
The optional correlation check uses the full tensor from step5.
"""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npp_paths import dataset_dir

HERE = os.path.dirname(os.path.abspath(__file__))
# Per-movie clip counts (seconds), in clip-id order. movie1: ids 1..728, etc.
MOVIE_COUNTS = [728, 792, 745, 775]
HRF_LAG_SEC = 4  # hemodynamic delay used in preprocessing


def build_clip_coords(clip_times_path=None):
    """Return arrays mapping 0-based clip index -> (movie_id, second_in_movie).

    Clips are laid out movie-by-movie in id order, and within a movie they are
    consecutive 1-second segments, so the second-within-movie is just the
    running index inside that movie. clip_times_24.npy is used only to validate
    the per-movie counts.
    """
    import numpy as np

    movie_of = []
    sec_of = []
    for m, n in enumerate(MOVIE_COUNTS):
        movie_of.extend([m] * n)
        sec_of.extend(range(n))
    movie_of = np.asarray(movie_of, dtype=np.int64)
    sec_of = np.asarray(sec_of, dtype=np.int64)

    if clip_times_path:
        c = np.load(clip_times_path, allow_pickle=True).item()
        counts = []
        for k in ['1', '2', '3', '4']:
            arr = np.asarray(c[k])
            counts.append(sum(int(arr[i, 1] / 24) - int(arr[i, 0] / 24)
                              for i in range(len(arr))))
        if counts != MOVIE_COUNTS:
            print(f'  [warn] clip_times counts {counts} != assumed {MOVIE_COUNTS}; '
                  'using clip_times counts instead.')
            movie_of, sec_of = [], []
            for m, n in enumerate(counts):
                movie_of.extend([m] * n)
                sec_of.extend(range(n))
            movie_of = np.asarray(movie_of, dtype=np.int64)
            sec_of = np.asarray(sec_of, dtype=np.int64)
    return movie_of, sec_of


def current_random_split(num=3040, ratio=0.1, seed=42):
    """Reproduce step6's shuffle-then-cut split in-memory."""
    import numpy as np

    rng = np.random.RandomState(seed)
    ids = np.arange(num)
    rng.shuffle(ids)
    n_test = int(num * ratio)
    return sorted(ids[n_test:].tolist()), sorted(ids[:n_test].tolist())


def temporal_gap_diagnostics(train_ids, test_ids, movie_of, sec_of, embargo):
    """For each test clip, nearest-train temporal gap (same movie, in seconds)."""
    import numpy as np

    train_ids = np.asarray(train_ids)
    test_ids = np.asarray(test_ids)

    # Group training seconds by movie for fast nearest-neighbour lookup.
    train_secs_by_movie = {}
    for m in range(len(MOVIE_COUNTS)):
        sel = train_ids[movie_of[train_ids] == m]
        train_secs_by_movie[m] = np.sort(sec_of[sel])

    gaps = np.full(test_ids.size, np.inf)
    for i, cid in enumerate(test_ids):
        m, s = movie_of[cid], sec_of[cid]
        ts = train_secs_by_movie[m]
        if ts.size == 0:
            continue
        pos = np.searchsorted(ts, s)
        cand = []
        if pos < ts.size:
            cand.append(abs(ts[pos] - s))
        if pos > 0:
            cand.append(abs(ts[pos - 1] - s))
        gaps[i] = min(cand)

    finite = gaps[np.isfinite(gaps)]
    n = test_ids.size
    out = {
        'n_test': int(n),
        'gap_min': float(finite.min()) if finite.size else float('nan'),
        'gap_median': float(np.median(finite)) if finite.size else float('nan'),
        'gap_mean': float(finite.mean()) if finite.size else float('nan'),
        'frac_within_hrf': float(np.mean(gaps <= HRF_LAG_SEC)),
        'frac_within_embargo': float(np.mean(gaps <= embargo)),
        'frac_immediate_neighbor': float(np.mean(gaps <= 1)),
    }
    return out, gaps


def fmri_adjacency_corr(train_ids, test_ids, movie_of, sec_of, data_root, subj):
    """Compare each test clip with its nearest training clip within the lag window."""
    import numpy as np

    alias = f"subj0{subj}"
    full_path = Path(data_root) / alias / f"{alias}_train_fmri.pt"
    if not full_path.is_file():
        print(f"Skipping fMRI check: no full tensor for {alias} from step5.")
        return None

    import torch
    fmri = torch.load(full_path, map_location="cpu", weights_only=True).float().numpy()
    if fmri.shape[0] != movie_of.size:
        print(f'  [skip] fMRI check: tensor has {fmri.shape[0]} clips, '
              f'expected {movie_of.size}.')
        return None

    is_train = np.zeros(movie_of.size, dtype=bool)
    is_train[np.asarray(train_ids)] = True

    rs = []
    for cid in test_ids:
        m, s = movie_of[cid], sec_of[cid]
        # nearest adjacent training clip within HRF lag in same movie
        best = None
        for d in range(1, HRF_LAG_SEC + 1):
            for nb in (cid - d, cid + d):
                if 0 <= nb < movie_of.size and movie_of[nb] == m and is_train[nb]:
                    best = nb
                    break
            if best is not None:
                break
        if best is None:
            continue
        a = fmri[cid].ravel()
        b = fmri[best].ravel()
        if a.std() > 0 and b.std() > 0:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    if not rs:
        return None
    rs = np.asarray(rs)
    return {
        'n_pairs': int(rs.size),
        'adj_corr_mean': float(rs.mean()),
        'adj_corr_median': float(np.median(rs)),
        'adj_corr_p90': float(np.percentile(rs, 90)),
    }


def main():
    ap = argparse.ArgumentParser(description='Diagnose HCP split leakage.')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--split-json', type=Path,
                       help='Split JSON. Default: hcp_train_test_split_used.json.')
    group.add_argument('--legacy-random', action='store_true',
                       help='Compare against the earlier random split (seed 42, 10%% test).')
    ap.add_argument('--clip-times', type=str,
                    default=os.path.join(HERE, 'clip_times_24.npy'))
    ap.add_argument('--embargo', type=int, default=HRF_LAG_SEC,
                    help='Embargo window in seconds for the within-embargo metric '
                         f'(default {HRF_LAG_SEC} = HRF lag).')
    ap.add_argument('--data-root', type=Path, default=None,
                    help='HCP preprocessing directory. Also enables the fMRI check.')
    ap.add_argument('--subj', type=int, choices=[1, 2, 3], default=1)
    ap.add_argument('--dry-run', action='store_true', help='Report without writing JSON.')
    args = ap.parse_args()
    if args.embargo < 0:
        ap.error("--embargo must be nonnegative")
    root = args.data_root or dataset_dir("hcp")
    if not Path(args.clip_times).is_file():
        ap.error("Missing clip times. Supply the trusted clip_times_24.npy file.")
    movie_of, sec_of = build_clip_coords(args.clip_times)
    if args.legacy_random:
        train_ids, test_ids = current_random_split(movie_of.size)
        print("Legacy random split (seed 42, 10% test).")
    else:
        args.split_json = args.split_json or root / "hcp_train_test_split_used.json"
        if not args.split_json.is_file():
            ap.error(f"Missing split: {args.split_json}. Supply --split-json or run step6.")
        sp = json.loads(args.split_json.read_text(encoding="utf-8"))
        train_ids, test_ids = sp["train"], sp["test"]
        print(f"Loaded split: {args.split_json.name}")
    print(f"Clips: {movie_of.size} total, {len(train_ids)} train, {len(test_ids)} test")

    stats, _ = temporal_gap_diagnostics(
        train_ids, test_ids, movie_of, sec_of, args.embargo)

    print('=' * 64)
    print('Temporal-adjacency leakage (within-movie nearest training clip)')
    print('-' * 64)
    print(f"  test clips                         : {stats['n_test']}")
    print(f"  nearest-train gap  min / median    : "
          f"{stats['gap_min']:.0f}s / {stats['gap_median']:.0f}s")
    print(f"  test clips touching a train clip within:")
    print(f"     1 s (immediate neighbour)       : {stats['frac_immediate_neighbor']*100:5.1f}%")
    print(f"     {HRF_LAG_SEC} s (HRF lag): {stats['frac_within_hrf']*100:5.1f}%")
    print(f"     {args.embargo} s (embargo window)            : {stats['frac_within_embargo']*100:5.1f}%")
    print('=' * 64)
    out = {"split_json": args.split_json.name if args.split_json else None,
           "legacy_random": args.legacy_random, "embargo_sec": args.embargo,
           "hrf_lag_sec": HRF_LAG_SEC, "temporal": stats}
    if args.data_root:
        print('fMRI-based adjacency correlation check')
        print('-' * 64)
        fc = fmri_adjacency_corr(train_ids, test_ids, movie_of, sec_of,
                                 args.data_root, args.subj)
        if fc:
            out["fmri"] = fc
            print(f"  adjacent train/test pairs          : {fc['n_pairs']}")
            print(f"  fMRI corr  mean / median / p90     : "
                  f"{fc['adj_corr_mean']:.3f} / {fc['adj_corr_median']:.3f} / "
                  f"{fc['adj_corr_p90']:.3f}")
        print()

    if args.dry_run:
        return
    target = args.split_json.parent if args.split_json else root
    target.mkdir(parents=True, exist_ok=True)
    name = "legacy_split_diagnostics.json" if args.legacy_random else "split_leakage_diagnostics.json"
    (target / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {name}")


if __name__ == '__main__':
    main()
