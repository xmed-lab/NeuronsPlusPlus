"""Generate an HCP split with temporal blocks and an exclusion gap.

Within each movie, choose whole blocks of clips for testing. Exclude
training clips within the requested number of seconds of any test clip.
The defaults yield 355 held-out clips across the four movies.

Run step6_split_dataset.py to slice the tensors and diagnose_split_leakage.py
to verify the resulting clip IDs.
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
MOVIE_COUNTS = [728, 792, 745, 775]  # clips per movie, in id order


def build_movie_index(clip_times_path=None, counts=MOVIE_COUNTS):
    """0-based clip id -> movie index, validating against clip_times if present."""
    import numpy as np

    if clip_times_path:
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
    import numpy as np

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
    ap.add_argument('--data-root', type=Path, default=dataset_dir("hcp"),
                    help='Output directory shared with step6.')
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

    if not 0 < args.test_ratio < 1 or args.block_sec <= 0 or args.embargo_sec < 0:
        ap.error("Use 0 < test ratio < 1, positive blocks and a nonnegative embargo.")
    if not Path(args.clip_times).is_file():
        ap.error("Missing clip times. Supply the trusted clip_times_24.npy file.")
    import numpy as np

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

    if not train_ids or not test_ids:
        ap.error("Split parameters produce an empty training or test set.")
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
    print("Next: run step6_split_dataset.py with the same data root.")


if __name__ == '__main__':
    main()
