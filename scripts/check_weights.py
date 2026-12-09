"""List recipes or verify local adapter files against WEIGHTS.json."""
import argparse
import os
from pathlib import Path

from brickicl.weights import load_registry, resolve_recipe, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--recipe")
    parser.add_argument("--list", action="store_true", help="List recipes without loading weights")
    parser.add_argument("--hash", action="store_true", help="Verify SHA-256 of every selected adapter")
    args = parser.parse_args()
    registry, manifest = load_registry(args.manifest)
    if args.list:
        print("\n".join(registry["recipes"]))
        return
    root = Path(args.root or os.environ.get("BRICKICL_WEIGHTS_ROOT", manifest.parent)).resolve()
    selected = None
    if args.recipe:
        _, adapters = resolve_recipe(args.recipe, root, manifest)
        selected = set(map(Path, adapters))
    base = root / registry["base_model"]["path"]
    errors = [] if (base / "config.json").is_file() else [f"Missing base model config: {base}"]
    checked = 0
    for weight in registry["weights"]:
        folder = root / weight["path"]
        if selected is not None and folder not in selected:
            continue
        checked += 1
        tensor = folder / weight["file"]
        if not (folder / "adapter_config.json").is_file():
            errors.append(f"Missing adapter config: {folder}")
        if not tensor.is_file():
            errors.append(f"Missing adapter tensor: {tensor}")
        elif tensor.stat().st_size != weight["bytes"]:
            errors.append(f"Size mismatch: {tensor}")
        elif args.hash and sha256(tensor) != weight["sha256"]:
            errors.append(f"SHA-256 mismatch: {tensor}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"Checked {checked} adapter directories; base model: {base}")


if __name__ == "__main__":
    main()
