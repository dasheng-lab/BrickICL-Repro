"""Optional public-model / authorized-dataset fetcher. Never embeds or logs private share URLs."""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',action='append',default=[],help='Public Hugging Face repo ID, e.g. Qwen/Qwen3-0.6B or kulits/BrickNet-0.6B-PT');p.add_argument('--dataset-manifest',type=Path,help='Private local JSON list of {filename,url,sha256}; obtain URLs from the dataset authors');args=p.parse_args()
 if not args.model and not args.dataset_manifest:p.error('Select --model and/or --dataset-manifest. Dataset access: https://forms.gle/dm4eYSa5gh4DqzRT6')
 args.output.mkdir(parents=True,exist_ok=True)
 for repo in args.model:
  from huggingface_hub import snapshot_download
  snapshot_download(repo_id=repo,local_dir=args.output/repo.replace('/','--'))
 if args.dataset_manifest:
  for item in json.loads(args.dataset_manifest.read_text(encoding='utf-8')):
   filename=item['filename'];assert filename==Path(filename).name and filename not in ('.','..')
   assert item['url'].startswith('https://'),'HTTPS URLs only'
   dest=args.output/filename;temporary=dest.with_suffix(dest.suffix+'.partial')
   try:
    with urllib.request.urlopen(item['url'],timeout=60) as src,temporary.open('wb') as out:shutil.copyfileobj(src,out)
   except Exception:raise RuntimeError(f'Download failed for {filename}; inspect access locally. URL omitted from logs.') from None
   if item.get('sha256'):
    h=hashlib.sha256()
    with temporary.open('rb') as f:
     for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    if h.hexdigest()!=item['sha256']:raise RuntimeError(f'Checksum mismatch for {filename}; final file not replaced')
   temporary.replace(dest);print('Saved',filename)
if __name__=='__main__':main()
