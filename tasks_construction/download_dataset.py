import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks_construction import _common as tasks


if __name__ == "__main__":
    tasks.download("gongzx/cc2017_dataset", "cc2017")
