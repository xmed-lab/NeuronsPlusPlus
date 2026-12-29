import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def fix_one(src_path, dst_path, dset_name="betas"):
    """Read NSD betas through HDF5's low-level API into little-endian float32."""
    import h5py
    import numpy as np

    src_path, dst_path = Path(src_path), Path(dst_path)
    if not src_path.is_file():
        print(f"Skipping missing file: {src_path}")
        return
    if dst_path.resolve() == src_path.resolve():
        raise ValueError("Source and destination must differ")

    # Some source beta files have a dtype unsupported by h5py's high-level API.
    source = h5py.h5f.open(os.fsencode(src_path), h5py.h5f.ACC_RDONLY)
    try:
        dataset = h5py.h5d.open(source, dset_name.encode())
        try:
            shape = dataset.get_space().get_simple_extent_dims()
            arr = np.empty(shape, dtype="<f4")
            dataset.read(h5py.h5s.ALL, h5py.h5s.ALL, arr, mtype=h5py.h5t.IEEE_F32LE)
        finally:
            dataset.close()
    finally:
        source.close()
    with h5py.File(dst_path, "w") as target:
        target.create_dataset(dset_name, data=arr, dtype="float32", chunks=True)
    print(f"Saved {dst_path}")


def batch_fix_subjects(subjects=range(1, 9), root_dir=None):
    from npp_paths import dataset_dir

    root = Path(root_dir) if root_dir else dataset_dir("nsd")
    for subject in subjects:
        stem = f"betas_all_subj{subject:02d}_fp32_renorm"
        fix_one(root / f"{stem}.hdf5", root / f"{stem}_fixed.h5")


if __name__ == "__main__":
    cli = tasks.parser("Write float32 copies of selected NSD beta datasets.", "nsd")
    cli.add_argument("--subjects", nargs="+", type=int, choices=range(1, 9), default=range(1, 9))
    args = cli.parse_args()
    batch_fix_subjects(args.subjects, args.data_dir)
