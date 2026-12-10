"""Resolve ordered adapter recipes in WEIGHTS.json."""
import hashlib
import json
import os
from pathlib import Path


def load_registry(path=None):
    path = Path(path or os.environ.get("BRICKICL_WEIGHTS_MANIFEST", Path(__file__).resolve().parents[2] / "WEIGHTS.json"))
    return json.loads(path.read_text(encoding="utf-8")), path


def resolve_recipe(name, root=None, manifest=None):
    registry, path = load_registry(manifest)
    root = Path(root or os.environ.get("BRICKICL_WEIGHTS_ROOT", path.parent)).expanduser().resolve()
    try:
        recipe = registry["recipes"][name]
    except KeyError:
        raise ValueError(f"Unknown weight recipe {name!r}; see {path}") from None
    base = root / recipe["base"]
    adapters = [root / value for value in recipe["adapters"]]
    missing = [str(p) for p in [base, *adapters] if not p.is_dir()]
    if missing:
        raise FileNotFoundError("Weight directories missing: " + ", ".join(missing))
    return str(base), list(map(str, adapters))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
