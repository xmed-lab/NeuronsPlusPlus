import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


if __name__ == "__main__":
    tasks.download(
        "pscotti/mindeyev2", "nsd",
        ignore_patterns=["train_logs/**", "evals/**", "human_trials_mindeye2.ipynb",
                         "subj01_annots.npy", "shared1000.npy"],
    )
