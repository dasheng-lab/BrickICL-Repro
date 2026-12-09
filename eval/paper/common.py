"""Paths and readers shared by the paper figure builders."""
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
P = Path(os.environ.get('BRICKICL_PROJECT_ROOT', CODE.parents[1])).resolve()
ROOT = Path(os.environ['BRICKICL_RESULTS_ROOT']).resolve()
OUTPUT = Path(os.environ['BRICKICL_PLOT_OUTPUT']).resolve()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checkpoint_path(value):
    path = Path(value)
    original = '/2023533011/limzh/shensx/brickICL/'
    if value.startswith(original):
        return P / value[len(original):]
    return path if path.is_absolute() else P / path
