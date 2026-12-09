"""Verify bundled sample counts and reported point estimates, without GPU or original datasets."""
import json,math
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
def load(name):return json.loads((ROOT/'data'/name).read_text(encoding='utf-8'))
def main():
 for name,n in [('completion_100.json',100),('completion_18.json',18)]:
  data=load(name)
  for arm,record in data.items():
   cases=record['cases'];assert len(cases)==2*n and len({r['source_key'] for r in cases})==n
   grouped={};f1={'original':[],'stretched':[]}
   for row in cases:
    assert row['prime']==1 and len(row['samples'])==4
    hits=sum(s['long_feature'] for s in row['samples']);grouped.setdefault(row['source_key'],{})[row['condition']]=math.log((hits+.5)/(4-hits+.5))
    f1[row['condition']].extend(s['pose_f1'] for s in row['samples'])
   delta=mean(v['stretched']-v['original'] for v in grouped.values());m=record['metrics']
   assert abs(delta-m['delta'])<1e-10,(arm,'delta')
   for condition in f1:assert abs(mean(f1[condition])-m['f1'][condition])<1e-10,(arm,condition)
  print(name,':',len(data),'models, counts and metrics verified')
 physical=load('physical.json')
 for arm,modes in physical.items():
  for mode in ['natural','no_eos']:
   rows=modes[mode]
   if not rows:continue
   assert len(rows)==64
   for row in rows:
    assert 0<=row['valid_length']<=100
    assert row['collision_free_length'] is None or 0<=row['collision_free_length']<=row['valid_length']
 print('Independent-generation counts and length bounds verified')
 assets=json.loads((ROOT/'assets/render_provenance.json').read_text(encoding='utf-8'))
 for scene in assets:
  assert (ROOT/'assets/renders'/(scene['scene']+'.png')).is_file()
  assert (ROOT/'assets/ldraw'/scene['file']).is_file()
 print(len(assets),'Viewer scenes and source LDraw files verified')
if __name__=='__main__':main()
