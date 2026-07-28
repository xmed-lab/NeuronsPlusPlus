"""
Group-aware, embargoed HCP train/test re-split (leakage-free).

Replaces the random shuffle-then-cut split (step6) that causes severe temporal
leakage (see diagnose_split_leakage.py: 100% of test clips have a training clip
within the 4 s HRF lag).

Strategy
--------
Clips are 1-second segments laid out movie-by-movie in id order
(movie1=728, movie2=792, movie3=745, movie4=775; 3040 total). We:

  1. Split *within each movie* so all four movies are represented in both sets
     (group-aware by movie, and the test set is not dominated by one film).
  2. Within a movie, cut the timeline into contiguous BLOCKS of `block_sec`
     seconds and assign whole blocks to train/test. Adjacent clips therefore
     stay on the same side except at block boundaries.
  3. At every train/test boundary, drop an EMBARGO of `embargo_sec` clips from
     the *training* side so that no retained training clip lies within the HRF
     lag of a test clip. This removes the residual boundary leakage.

The result is written in the SAME format as step6 (hcp_train_test_split.json,
hcp_train_ids.npy, hcp_test_ids.npy) plus a *_groupaware suffix, so the rest of
step6's data-slicing logic (or a re-run of step6 reading these ids) is unchanged.

Usage
-----
  python Data_preprocess/HCP_v3/step6b_group_aware_split.py \
      --data-root /path/to/HCP_preprocessed \
      --test-ratio 0.1 --block-sec 30 --embargo-sec 4 --seed 42

Then re-run the downstream slicing for these ids (fMRI / frames / captions /
masks) exactly as step6 does, and regenerate CLIP embeds / key objects.
Verify with:
  python Data_preprocess/HCP_v3/diagnose_split_leakage.py \
      --split-json /path/to/HCP_preprocessed/hcp_train_test_split_groupaware.json
"""

import os
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MOVIE_COUNTS = [728, 792, 745, 775]  # clips per movie, in id order


def build_movie_index(clip_times_path=None, counts=MOVIE_COUNTS):
    """0-based clip id -> movie index, validating against clip_times if present."""
    if clip_times_path and os.path.exists(clip_times_path):
        c = np.load(clip_times_path, allow_pickle=True).item()
        got = []
        for k in ['1', '2', '3', '4']:
            arr = np.asarray(c[k])
            got.append(sum(int(arr[i, 1] / 24) - int(arr[i, 0] / 24)
                           for i in range(len(arr))))
        if got != counts:
            print(f'  [warn] clip_times counts {got} != {counts}; using clip_times.')
            counts = got
    movie_of = []
    for m, n in enumerate(counts):
        movie_of.extend([m] * n)
    return np.asarray(movie_of, dtype=np.int64), counts


def split_one_movie(n, test_ratio, block_sec, embargo_sec, rng):
    """Return (train_local, test_local) 0-based indices within a single movie.

    Blocks of block_sec are assigned to test until ~test_ratio is reached; an
    embargo of embargo_sec clips is removed from the training side of every
    train/test boundary so no training clip is within the HRF lag of a test clip.
    """
    n_blocks = int(np.ceil(n / block_sec))
    block_ids = np.arange(n_blocks)
    # Choose test blocks at random (whole-block), targeting test_ratio of clips.
    rng.shuffle(block_ids)
    target_test = int(round(n * test_ratio))
    test_block_set, acc = set(), 0
    for b in block_ids:
        if acc >= target_test:
            break
        start = b * block_sec
        end = min((b + 1) * block_sec, n)
        test_block_set.add(int(b))
        acc += end - start

    is_test = np.zeros(n, dtype=bool)
    for b in test_block_set:
        is_test[b * block_sec: min((b + 1) * block_sec, n)] = True

    # Embargo: drop training clips within embargo_sec of any test clip.
    embargoed = np.zeros(n, dtype=bool)
    test_pos = np.where(is_test)[0]
    for p in test_pos:
        lo = max(0, p - embargo_sec)
        hi = min(n, p + embargo_sec + 1)
        embargoed[lo:hi] = True
    embargoed &= ~is_test  # only training-side clips are embargoed/removed

    train_local = np.where(~is_test & ~embargoed)[0]
    test_local = np.where(is_test)[0]
    return train_local, test_local, int(embargoed.sum())


def main():
    ap = argparse.ArgumentParser(description='Group-aware embargoed HCP re-split.')
    ap.add_argument('--data-root', type=str,
                    default='/mnt/afs/share/HN_Projs/DATASETS/HCP_preprocessed',
                    help='Where to write the split files (same as step6 DATA_ROOT).')
    ap.add_argument('--clip-times', type=str,
                    default=os.path.join(HERE, 'clip_times_24.npy'))
    ap.add_argument('--test-ratio', type=float, default=0.1)
    ap.add_argument('--block-sec', type=int, default=30,
                    help='Contiguous block length in seconds (default 30).')
    ap.add_argument('--embargo-sec', type=int, default=4,
                    help='Embargo window in seconds (default 4 = HRF lag).')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dry-run', action='store_true',
                    help='Compute and report the split without writing files.')
    args = ap.parse_args()

    movie_of, counts = build_movie_index(args.clip_times)
    total = int(movie_of.size)
    rng = np.random.RandomState(args.seed)

    train_ids, test_ids, n_embargo = [], [], 0
    offset = 0
    print('=' * 64)
    print('Group-aware embargoed re-split (per movie)')
    print('-' * 64)
    for m, n in enumerate(counts):
        tr_local, te_local, emb = split_one_movie(
            n, args.test_ratio, args.block_sec, args.embargo_sec, rng)
        train_ids.extend((tr_local + offset).tolist())
        test_ids.extend((te_local + offset).tolist())
        n_embargo += emb
        print(f'  movie {m+1}: n={n:4d}  train={tr_local.size:4d}  '
              f'test={te_local.size:3d}  embargoed(dropped)={emb:3d}')
        offset += n

    train_ids = sorted(train_ids)
    test_ids = sorted(test_ids)
    print('-' * 64)
    print(f'  TOTAL: train={len(train_ids)}  test={len(test_ids)}  '
          f'dropped(embargo)={n_embargo}  '
          f'(test ratio {len(test_ids)/total*100:.1f}%)')
    print('=' * 64)

    split_dict = {
        'train': train_ids,
        'test': test_ids,
        'num_train': len(train_ids),
        'num_test': len(test_ids),
        'num_embargoed_dropped': n_embargo,
        'random_seed': args.seed,
        'test_ratio': args.test_ratio,
        'block_sec': args.block_sec,
        'embargo_sec': args.embargo_sec,
        'method': 'group_aware_block_embargo',
        'note': ('Whole contiguous blocks assigned per movie; training clips '
                 'within embargo_sec of any test clip are dropped to remove HRF '
                 'leakage. Replaces the random shuffle split of step6.'),
    }

    if args.dry_run:
        print('\n[dry-run] no files written.')
        return

    os.makedirs(args.data_root, exist_ok=True)
    jpath = os.path.join(args.data_root, 'hcp_train_test_split_groupaware.json')
    with open(jpath, 'w') as f:
        json.dump(split_dict, f, indent=2)
    np.save(os.path.join(args.data_root, 'hcp_train_ids_groupaware.npy'),
            np.array(train_ids))
    np.save(os.path.join(args.data_root, 'hcp_test_ids_groupaware.npy'),
            np.array(test_ids))
    print(f'\nWrote:\n  {jpath}\n'
          f'  hcp_train_ids_groupaware.npy / hcp_test_ids_groupaware.npy')
    print('\nNext: re-run step6 data slicing using these ids (or point step6 at '
          'this json), then regenerate CLIP embeds / key objects, and retrain.')


if __name__ == '__main__':
    main()
