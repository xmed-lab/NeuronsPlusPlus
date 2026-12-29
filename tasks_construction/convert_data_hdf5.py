import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


def main():
    cli = tasks.parser("Convert one CC2017 fMRI tensor to compressed HDF5.", "cc2017")
    cli.add_argument("--mode", choices=("train", "test"), default="test")
    cli.add_argument("--subj", type=int, choices=(1, 2, 3), default=1)
    cli.add_argument("--input", type=Path, help="Override the source tensor.")
    cli.add_argument("--output", type=Path, help="Override the destination HDF5 file.")
    args = cli.parse_args()
    source = args.input or args.data_dir / "fmri" / f"subject{args.subj}_{args.mode}_fmri.pt"
    if args.input is None and not source.exists():
        source = args.data_dir / f"subj{args.subj:02d}_{args.mode}_fmri.pt"
    tasks.require_file(source)
    target = args.output or source.with_suffix(".h5")
    if source.resolve() == target.resolve():
        cli.error("Input and output must be different files.")

    import h5py
    import torch

    tensor = torch.load(source, map_location="cpu")
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.numpy()
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(target, "w") as f:
        f.create_dataset("fmri", data=tensor, compression="gzip", chunks=True)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
