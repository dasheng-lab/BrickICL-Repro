"""Install the static renderer assets required by both BrickICL Viewer modes."""

import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--viewer", type=Path, required=True)
    args = parser.parse_args()

    vendor = args.project / "brickicl/playground/static/vendor"
    palette = args.project / "baseline/repro/viewer/colors.ldr"
    if "const REVISION = '170'" not in (vendor / "build/three.module.js").read_text(encoding="utf-8"):
        raise ValueError("This viewer requires Three.js r170")
    for page in ("index.html", "paper.html"):
        if "./vendor-three-170/" not in (args.viewer / page).read_text(encoding="utf-8"):
            raise ValueError(f"{page} does not reference vendor-three-170")

    shutil.copytree(vendor, args.viewer / "vendor-three-170", dirs_exist_ok=True)
    shutil.copy2(palette, args.viewer / "colors.ldr")


if __name__ == "__main__":
    main()
