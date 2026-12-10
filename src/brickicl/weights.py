"""Resolve ordered adapter recipes in configs/models.json."""
import hashlib
import json
import os
from pathlib import Path


def load_registry(path=None):
    source_config = Path(__file__).resolve().parents[2] / 'configs/models.json'
    installed_config = Path(__file__).with_name('model_registry.json')
    default = source_config if source_config.is_file() else installed_config
    path = Path(path or os.environ.get("BRICKICL_MODELS", default))
    return json.loads(path.read_text(encoding="utf-8")), path


def resolve_recipe(name, root=None, manifest=None):
    registry, path = load_registry(manifest)
    default_root = path.parent.parent if path.parent.name == 'configs' else Path.cwd()
    root = Path(root or os.environ.get("BRICKICL_WEIGHTS_ROOT", default_root)).expanduser().resolve()
    try:
        recipe = registry["recipes"][name]
    except KeyError:
        raise ValueError(f"Unknown weight recipe {name!r}; see {path}") from None
    base = root / recipe["base"]
    base = str(base) if base.is_dir() else registry['base_model']['huggingface_id']
    public = {item['path']: item.get('huggingface_id') for item in registry['weights']}
    adapters, missing = [], []
    for value in recipe['adapters']:
        local = root / value
        if local.is_dir():
            adapters.append(str(local))
        elif public.get(value):
            adapters.append(public[value])
        else:
            missing.append(str(local))
    if missing:
        raise FileNotFoundError("Weight directories missing: " + ", ".join(missing))
    return base, adapters


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='List model recipes or verify local adapter files.')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--recipe')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--hash', action='store_true', help='Also verify adapter SHA-256 checksums')
    args = parser.parse_args()
    registry, path = load_registry(args.config)
    if args.list:
        print('\n'.join(registry['recipes']))
        return
    default_root = path.parent.parent if path.parent.name == 'configs' else Path.cwd()
    root = Path(args.root or os.environ.get('BRICKICL_WEIGHTS_ROOT', default_root)).resolve()
    selected = None
    if args.recipe:
        if args.recipe not in registry['recipes']:
            parser.error(f'Unknown recipe: {args.recipe}')
        selected = set(registry['recipes'][args.recipe]['adapters'])
    checked, errors = 0, []
    for item in registry['weights']:
        if selected is not None and item['path'] not in selected:
            continue
        folder = root/item['path']
        tensor = folder/item['file']
        checked += 1
        if not tensor.is_file() or not (folder/'adapter_config.json').is_file():
            errors.append(f'Missing adapter files: {folder}')
        elif tensor.stat().st_size != item['bytes']:
            errors.append(f'Adapter size mismatch: {tensor}')
        elif args.hash and sha256(tensor) != item['sha256']:
            errors.append(f'Adapter checksum mismatch: {tensor}')
    if errors:
        parser.exit(1, '\n'.join(errors) + '\n')
    print(f'Checked {checked} local adapters under {root}')
