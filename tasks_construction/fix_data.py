import os
import numpy as np
import h5py

ROOT = "/mnt/afs/250010218/HN_Projs/DATASETS/NSD"
DSET_NAME = "betas"

def fix_one(src_path: str, dst_path: str, dset_name: str = "betas"):
    print(f"\n[INFO] fixing: {src_path}")
    if not os.path.exists(src_path):
        print(f"[SKIP] not found: {src_path}")
        return

    # low-level open (avoid touching dset.dtype)
    fid = h5py.h5f.open(src_path.encode(), h5py.h5f.ACC_RDONLY)
    did = h5py.h5d.open(fid, dset_name.encode())

    space = did.get_space()
    shape = space.get_simple_extent_dims()
    print("[INFO] shape:", shape)

    arr = np.empty(shape, dtype=np.float32)

    # Force memory dtype = IEEE float32 little-endian
    did.read(h5py.h5s.ALL, h5py.h5s.ALL, arr, mtype=h5py.h5t.IEEE_F32LE)

    did.close()
    fid.close()

    # write new file
    with h5py.File(dst_path, "w") as f:
        f.create_dataset(dset_name, data=arr, dtype="float32", chunks=True)

    print(f"[OK] saved -> {dst_path}")


def batch_fix_subjects(subjects=range(1, 9)):
    for s in subjects:
        subj = f"subj{s:02d}"
        src = os.path.join(ROOT, f"betas_all_{subj}_fp32_renorm.hdf5")
        dst = os.path.join(ROOT, f"betas_all_{subj}_fp32_renorm_fixed.h5")
        fix_one(src, dst, dset_name=DSET_NAME)


if __name__ == "__main__":
    batch_fix_subjects(range(1, 9))
