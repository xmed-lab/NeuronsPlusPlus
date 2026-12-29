"""Filesystem defaults shared by the command-line tools. Importing creates no files."""

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATASETS = {"nsd": "NSD", "cc2017": "cc2017_dataset", "hcp": "HCP_preprocessed"}


def _root(variable, folder):
    return Path(os.environ.get(variable) or REPO_ROOT / folder).expanduser().resolve()


def data_root():
    return _root("NPP_DATA_ROOT", "data")


def dataset_dir(name):
    return data_root() / DATASETS[name]


def weights_root():
    return _root("NPP_WEIGHTS_ROOT", "pretrained_weights")


def output_root():
    return _root("NPP_OUTPUT_ROOT", "EXP")


def resource(name, weights_dir, legacy_dir):
    """Prefer a configured weight file, with support for the original NSD layout."""
    preferred = Path(weights_dir) / name
    old = Path(legacy_dir) / name
    return old if not preferred.is_file() and old.is_file() else preferred


def boolean(value):
    if value.lower() in ("1", "true", "yes", "on"):
        return True
    if value.lower() in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def add_switch(parser, name, default=False):
    """Accept legacy '--option False' and the equivalent '--no-option'."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--" + name, type=boolean, nargs="?", const=True, default=default)
    group.add_argument("--no-" + name, dest=name, action="store_false", default=default)


def blend_fraction(value):
    fraction = float(value)
    if not 0 <= fraction <= 1:
        raise argparse.ArgumentTypeError("blend weight must be between 0 and 1")
    return fraction
