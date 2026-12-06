"""Copy the Lab 02-08 Markdown guides from a clone of the course repository into data/.

    git clone https://github.com/7ossam-amir/csai302-course.git
    python fetch_guides.py --repo csai302-course

The submission already contains these copies in data/labs/labNN/README.md, so this step is
only needed to refresh them. Results in REPORT.md were produced with the bundled copies.
"""

import argparse
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", type=Path, required=True, help="path of the cloned csai302-course repository")
    args = p.parse_args()
    for n in range(2, 9):
        source = args.repo / "labs" / f"lab{n:02d}" / "README.md"
        if not source.exists():
            raise SystemExit(f"missing {source}")
        target = HERE / "data" / "labs" / f"lab{n:02d}" / "README.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        print(f"copied {source} -> {target.relative_to(HERE)}")


if __name__ == "__main__":
    main()
