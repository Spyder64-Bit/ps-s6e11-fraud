"""Write a Kaggle submission from saved test predictions.

Usage::

    python -m fraud.submit lgb_base                 # one experiment
    python -m fraud.submit blend --from-blend NAME  # a saved blend (see fraud.blend)
"""

from __future__ import annotations

import argparse

import pandas as pd

from fraud.cv import load_oof
from fraud.data import ID, ROOT, TARGET, test_ids


def write(name: str) -> str:
    _, test = load_oof(name)
    out = ROOT / "submissions" / f"{name}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame({ID: test_ids(), TARGET: test}).to_csv(out, index=False)
    return str(out.relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="experiment or blend name in oof/")
    print("Wrote", write(parser.parse_args().name))


if __name__ == "__main__":
    main()
