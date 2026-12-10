"""Export the parsed portion of generated assemblies as LDraw models."""
import argparse
from pathlib import Path
import re

from brickicl.jsonl import read_jsonl


def export_predictions(source, output):
    from bricknet import graph_to_ldr, parse_sample, tree_to_graph
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    exported = 0
    for index, row in enumerate(read_jsonl(source)):
        name = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(row.get('id', index)))[:80].strip('.') or str(index)
        for draw, sample in enumerate(row.get('samples', [])):
            completion = sample['text'] if isinstance(sample, dict) else sample
            parsed = parse_sample(row['prefix'] + completion)
            if not parsed.tree.parts:
                continue
            (output/f'{index:04d}_{name}_{draw}.ldr').write_text(
                graph_to_ldr(tree_to_graph(parsed.tree)), encoding='utf-8')
            exported += 1
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'{export_predictions(args.input, args.output)} LDraw models written to {args.output}')


if __name__ == '__main__':
    main()
