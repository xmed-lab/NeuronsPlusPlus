"""
HCP train/test split leakage diagnostics.

Why
---
HCP clips are 1-second segments cut *sequentially* from four movies
(movie1=728, movie2=792, movie3=745, movie4=775 clips; 3040 total). The current
split (step6_split_dataset.py) shuffles np.arange(3040) and takes 10% as test,
so temporally adjacent clips land on opposite sides of the split. Combined with
the ~4 s hemodynamic (HRF) lag, a test clip's fMRI overlaps the BOLD response to
its neighbours that are in the training set -> optimistic test scores. The 2-way
gain on HCP (+0.053) is exactly where this would inflate results.

This script quantifies the leakage WITHOUT retraining, by reconstructing each
clip's (movie, second-within-movie) coordinate from clip_times_24.npy and the
known per-movie clip counts, then measuring:

  (1) train/test temporal adjacency: for every test clip, the gap (in seconds,
      within the same movie) to the nearest *training* clip. A gap <= HRF lag
      means direct BOLD contamination.
  (2) fraction of test clips that have at least one training clip within an
      `embargo` window on either side.
  (3) optional fMRI-based check: correlation between each test clip's response
      and its temporally-adjacent training clip's response (if the per-subject
      fMRI tensors and split ids are available locally).

Usage
-----
  # split-geometry diagnostics only (needs just the split json + clip_times):
  python Data_preprocess/HCP_v3/diagnose_split_leakage.py \
      --split-json /path/to/hcp_train_test_split.json

  # also run the fMRI-correlation check:
  python Data_preprocess/HCP_v3/diagnose_split_leakage.py \
      --split-json /path/to/hcp_train_test_split.json \
      --data-root /path/to/HCP_preprocessed --subj 1

If --split-json is omitted, the script regenerates the *current* random split
in-memory (seed 42, 10%) so you can inspect leakage even before any files exist.
"""

import os
import json
import argparse

import numpy as np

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
    movie_of = []
    sec_of = []
    for m, n in enumerate(MOVIE_COUNTS):
        movie_of.extend([m] * n)
        sec_of.extend(range(n))
    movie_of = np.asarray(movie_of, dtype=np.int64)
    sec_of = np.asarray(sec_of, dtype=np.int64)

    if clip_times_path and os.path.exists(clip_times_path):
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
    rng = np.random.RandomState(seed)
    ids = np.arange(num)
    rng.shuffle(ids)
    n_test = int(num * ratio)
    return sorted(ids[n_test:].tolist()), sorted(ids[:n_test].tolist())


def temporal_gap_diagnostics(train_ids, test_ids, movie_of, sec_of, embargo):
    """For each test clip, nearest-train temporal gap (same movie, in seconds)."""
    train_ids = np.asarray(train_ids)
    test_ids = np.asarray(test_ids)
    is_train = np.zeros(movie_of.size, dtype=bool)
    is_train[train_ids] = True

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
    """Pearson r between each test clip's fMRI and its nearest *adjacent*
    training clip's fMRI (gap <= HRF lag). High r => the test response is
    largely explained by a training clip => leakage.
    """
    import torch
    full_path = os.path.join(data_root, f'{ {1:"100610",2:"102816",3:"104416"}[subj] }',
                             f'{ {1:"100610",2:"102816",3:"104416"}[subj] }_train_fmri.pt')
    # step5 writes the *full* 3040-clip tensor as <hcp_id>_train_fmri.pt
    if not os.path.exists(full_path):
        print(f'  [skip] fMRI check: {full_path} not found.')
        return None
    fmri = torch.load(full_path, map_location='cpu').float().numpy()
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
    ap.add_argument('--split-json', type=str, default=None,
                    help='hcp_train_test_split.json; if omitted, regenerates the '
                         'current random split in-memory.')
    ap.add_argument('--clip-times', type=str,
                    default=os.path.join(HERE, 'clip_times_24.npy'))
    ap.add_argument('--embargo', type=int, default=HRF_LAG_SEC,
                    help='Embargo window in seconds for the within-embargo metric '
                         f'(default {HRF_LAG_SEC} = HRF lag).')
    ap.add_argument('--data-root', type=str, default=None,
                    help='HCP_preprocessed root, to enable the fMRI-corr check.')
    ap.add_argument('--subj', type=int, default=1)
    args = ap.parse_args()

    movie_of, sec_of = build_clip_coords(args.clip_times)
    print(f'Clips: {movie_of.size} total; per-movie {MOVIE_COUNTS}; HRF lag {HRF_LAG_SEC}s\n')

    if args.split_json and os.path.exists(args.split_json):
        with open(args.split_json) as f:
            sp = json.load(f)
        train_ids, test_ids = sp['train'], sp['test']
        print(f'Loaded split: {args.split_json}')
    else:
        train_ids, test_ids = current_random_split(movie_of.size)
        print('No split json given -> reproducing current random split (seed 42, 10%).')
    print(f'  train={len(train_ids)}  test={len(test_ids)}\n')

    stats, gaps = temporal_gap_diagnostics(
        train_ids, test_ids, movie_of, sec_of, args.embargo)

    print('=' * 64)
    print('Temporal-adjacency leakage (within-movie nearest training clip)')
    print('-' * 64)
    print(f"  test clips                         : {stats['n_test']}")
    print(f"  nearest-train gap  min / median    : "
          f"{stats['gap_min']:.0f}s / {stats['gap_median']:.0f}s")
    print(f"  test clips touching a train clip within:")
    print(f"     1 s (immediate neighbour)       : {stats['frac_immediate_neighbor']*100:5.1f}%")
    print(f"     {HRF_LAG_SEC} s (HRF lag, direct BOLD overlap): {stats['frac_within_hrf']*100:5.1f}%")
    print(f"     {args.embargo} s (embargo window)            : {stats['frac_within_embargo']*100:5.1f}%")
    print('=' * 64)
    if stats['frac_within_hrf'] > 0.5:
        print('VERDICT: severe leakage — the majority of test clips have a training '
              'clip within the HRF lag. A group-aware re-split is warranted.')
    elif stats['frac_within_hrf'] > 0.1:
        print('VERDICT: non-trivial leakage — report a block-split robustness check '
              'and soften HCP claims.')
    else:
        print('VERDICT: limited temporal adjacency leakage.')
    print()

    if args.data_root:
        print('fMRI-based adjacency correlation check')
        print('-' * 64)
        fc = fmri_adjacency_corr(train_ids, test_ids, movie_of, sec_of,
                                 args.data_root, args.subj)
        if fc:
            print(f"  adjacent train/test pairs          : {fc['n_pairs']}")
            print(f"  fMRI corr  mean / median / p90     : "
                  f"{fc['adj_corr_mean']:.3f} / {fc['adj_corr_median']:.3f} / "
                  f"{fc['adj_corr_p90']:.3f}")
        print()

    # Persist a JSON next to the split for the paper appendix.
    out = {'split_json': args.split_json, 'embargo_sec': args.embargo,
           'hrf_lag_sec': HRF_LAG_SEC, 'temporal': stats}
    out_path = os.path.join(
        os.path.dirname(args.split_json) if args.split_json else HERE,
        'split_leakage_diagnostics.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
