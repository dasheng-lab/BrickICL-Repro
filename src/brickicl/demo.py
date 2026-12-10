"""Create a small reference-guided assembly task, with optional model inference."""
import argparse
import json
from pathlib import Path

# A hand-authored task: one complete tower and the first brick of its copy.
# All examples and models are generated at runtime; no dataset files are shipped.
PREFIX = '''a plate 2x4 | white
b brick 1x1 | red
a stud hole a stud a 0
c brick 1x1 | blue
b stud hole a stud a 0
d brick 1x1 | yellow
c stud hole a stud a 0
e brick 1x1 | red
a stud hole h stud a 0
'''
TARGET = '''f brick 1x1 | blue
e stud hole a stud a 0
g brick 1x1 | yellow
f stud hole a stud a 0
'''


def prepare(output):
    from bricknet import graph_to_ldr, parse_sample, tree_to_graph
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reference = parse_sample(PREFIX + TARGET)
    if reference.error is not None:
        raise ValueError(f'Demo reference does not parse: {reference.error}')
    row = {'id': 'two_towers', 'source_key': 'two_towers', 'condition': 'original',
           'prefix': PREFIX, 'target': TARGET, 'n_prefix': 5}
    (output/'input.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    (output/'reference.ldr').write_text(graph_to_ldr(tree_to_graph(reference.tree)), encoding='utf-8')
    context = parse_sample(PREFIX)
    (output/'prefix.ldr').write_text(graph_to_ldr(tree_to_graph(context.tree)), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/demo'))
    parser.add_argument('--generate', action='store_true', help='Also run the model, score it and export predictions')
    parser.add_argument('--recipe', default='bricknet_pt')
    parser.add_argument('--weights-root', type=Path)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    args = parser.parse_args()
    output = prepare(args.output)
    print(f'Assembly task: {output / "input.jsonl"}')
    print(f'LDraw models: {output / "prefix.ldr"}, {output / "reference.ldr"}')
    if args.generate:
        import subprocess
        import sys
        prediction = output/'predictions.jsonl'
        command = [sys.executable, '-m', 'brickicl', 'generate', '--recipe', args.recipe,
                   '--input', str(output/'input.jsonl'), '--output', str(prediction),
                   '--samples', '4', '--max-new-tokens', str(args.max_new_tokens)]
        if args.weights_root:
            command += ['--weights-root', str(args.weights_root)]
        subprocess.run(command, check=True)
        subprocess.run([sys.executable, '-m', 'brickicl', 'evaluate', '--predictions', str(prediction),
                        '--output', str(output/'scores.json')], check=True)
        subprocess.run([sys.executable, '-m', 'brickicl', 'export', str(prediction),
                        '--output', str(output/'models')], check=True)


if __name__ == '__main__':
    main()
