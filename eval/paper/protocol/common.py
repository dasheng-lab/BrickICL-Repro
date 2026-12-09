from pathlib import Path
import hashlib,json,os
P=Path(os.environ.get('BRICKICL_PROJECT_ROOT', Path(__file__).resolve().parents[3]))
OLD=Path(os.environ.get('BRICKICL_BENCHMARK_ROOT', P/'runs/success4_20261207'))
ROOT=Path(os.environ.get('BRICKICL_RESULTS_ROOT', P/'runs/final_evaluation_20261208'))
SEEDS=[20261122,20261205,20261219]
VERSION='final-report-first-n-color-success4-v1'
def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def save_rows(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in value));tmp.replace(path)
