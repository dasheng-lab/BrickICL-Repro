"""Plot completion scores from a demo or a local evaluation file."""
import argparse
import json
from pathlib import Path


def plot_scores(source, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(Path(source).read_text(encoding='utf-8'))
    rows = data.get('rows', [])
    if not rows or any(not isinstance(row.get('samples'), list) or not row['samples'] for row in rows):
        raise ValueError('Expected nonempty completion scores produced by brickicl evaluate')
    groups = {}
    for row in rows:
        groups.setdefault(row.get('condition') or 'completion', []).append(row)
    labels, f1, success = [], [], []
    for condition, values in sorted(groups.items()):
        works = {}
        for row in values:
            works.setdefault(row.get('source_key',row['id']), []).append(row)
        labels.append(condition.replace('_',' '))
        f1.append(float(np.mean([np.mean([r.get('pose_f1',np.mean([s['pose_f1'] for s in r['samples']]))
                    for r in repeats]) for repeats in works.values()])))
        success.append(float(np.mean([np.mean([r.get('success_at_4',any(s['success'] for s in r['samples']))
                    for r in repeats]) for repeats in works.values()]))*100)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for axis, values, title, limit, fmt in [(axes[0],f1,'Pose F1',1,'.3f'),
                                          (axes[1],success,'Success@4 (%)',100,'.1f')]:
        bars = axis.bar(labels,values,color='#2867a4',width=.55)
        axis.set(title=title,ylim=(0,limit*1.12))
        axis.bar_label(bars,labels=[format(value,fmt) for value in values],padding=4)
        axis.grid(axis='y',alpha=.2)
        axis.set_axisbelow(True)
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Reference-guided completion')
    for suffix in ['png','pdf']:
        fig.savefig(output/f'completion_scores.{suffix}',dpi=180)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,required=True,help='JSON produced by brickicl evaluate')
    parser.add_argument('--output',type=Path,default=Path('runs/figures'))
    args = parser.parse_args()
    try:
        output = plot_scores(args.scores,args.output)
    except (OSError,ValueError,KeyError) as error:
        parser.error(str(error))
    print(f'Completion plots: {output / "completion_scores.png"}, {output / "completion_scores.pdf"}')


if __name__ == '__main__':
    main()
