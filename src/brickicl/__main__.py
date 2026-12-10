"""Command-line interface: python -m brickicl <command>."""
import argparse
import importlib
import sys

COMMANDS = {
    'demo': ('brickicl.demo', 'Try a small repeated-assembly task'),
    'generate': ('brickicl.generation', 'Sample continuations from a base model and adapters'),
    'evaluate': ('brickicl.evaluation', 'Score completion Pose F1, Success@4 and paired log-odds'),
    'independent': ('brickicl.eval.independent', 'Score independent assembly validity'),
    'export': ('brickicl.export', 'Export generated assemblies as LDraw models'),
    'plot': ('brickicl.plotting', 'Plot demo or evaluation completion scores'),
    'weights': ('brickicl.weights', 'List model recipes or verify local weights'),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='brickicl', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    if not argv or argv[0] not in COMMANDS:
        parser.parse_args(argv)
        return
    module = importlib.import_module(COMMANDS[argv[0]][0])
    saved = sys.argv
    try:
        sys.argv = [f'brickicl {argv[0]}', *argv[1:]]
        module.main()
    finally:
        sys.argv = saved


if __name__ == '__main__':
    main()
