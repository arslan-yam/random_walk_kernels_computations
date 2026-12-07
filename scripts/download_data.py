"""Download the TU datasets of the TMLR experiments (run on the LOGIN node: compute nodes have no internet).

    python scripts/download_data.py                 # every approved dataset that is missing
    python scripts/download_data.py MUTAG NCI1      # only these
    python scripts/download_data.py --pending PROTEINS_full    # a dataset that still needs the authors' approval

Approved / pending lists: src/datasets.py (APPROVED, PENDING). Archives are
unpacked into tu_datasets/ (in .gitignore) with a path check on every member.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import datasets  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*")
    p.add_argument("--root", default="tu_datasets")
    p.add_argument("--pending", action="store_true", help="Allow datasets from datasets.PENDING.")
    a = p.parse_args()
    names = a.names or list(datasets.APPROVED)
    for name in names:
        if name in datasets.PENDING and not a.pending:
            print(f"{name}: pending approval, skipped (pass --pending once approved)")
            continue
        if name not in datasets.APPROVED and name not in datasets.PENDING:
            print(f"{name}: not in the registry of src/datasets.py, skipped")
            continue
        if name in ("ABIDE",):
            continue
        directory = datasets.download(name, a.root)
        data = datasets.load(name, a.root)
        print(f"{name}: {data.info['n_graphs']} graphs, mean {data.info['mean_nodes']:.1f} vertices -> {directory}")


if __name__ == "__main__":
    main()
