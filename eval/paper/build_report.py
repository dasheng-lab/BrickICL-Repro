from common import *
import csv,re,shutil,importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=OUTPUT;FIG=OUT/'fig';TABLE=OUT/'tables'
for p in [OUT,FIG,TABLE]:p.mkdir(parents=True,exist_ok=True)
META=read(CODE/'display_metadata.json');ALL=read(ROOT/'all_results.json');DATA={r['arm']:r for r in ALL if r['order']=='dfs'}
def label(arm):
    text=META['labels'].get(arm,arm)
    return text.replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('→',r'$\to$')
def num(v,d=2):return '--' if v is None else f'{v:.{d}f}'
def val(r,key):return r.get(key)
def metrics(r,include_length=True):
    x=[num(r.get('delta_log_odds'))]
    x += [num(r.get('pose_f1',{}).get(c),3) for c in ['original','stretched']]
    x += [num(r.get('success_at_4_percent',{}).get(c),1) for c in ['original','stretched']]
    if include_length:x += [num(r.get('generation',{}).get('no_eos',{}).get('valid_length',{}).get('mean'))]
    return x
def table(file,caption,headers,rows,alignment=None):
    alignment=alignment or 'l'+'r'*(len(headers)-1)
    text='\n'.join([r'\begin{table}[!htbp]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
        r'\caption{'+caption+'}',r'\resizebox{\linewidth}{!}{%',r'\begin{tabular}{@{}'+alignment+r'@{}}',r'\toprule',
        ' & '.join(headers)+r' \\',r'\midrule',*[' & '.join(row)+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}}',r'\end{table}',''])
    (TABLE/file).write_text(text)
HEAD=['Model',r'$\Delta$ log-odds','F1 orig.','F1 stretch.',r'Success@4 orig. (\%)',r'Success@4 stretch. (\%)','Valid length']
NOTE='Evaluation on 100 paired assemblies. Completion scores average three decoding seeds, four samples per condition and seed. Success@4 requires a one-to-one match of all first n generated target bricks in part, color and pose; later output is ignored.'
table('table1_objectives.tex',NOTE,HEAD[:-1],[[label(a),*metrics(DATA[a],False)] for a in ['frozen_official','fullg_pt','post_pt']])
table('table2_orders.tex','DFS-trained models evaluated under DFS and frontier test order. '+NOTE,['Test order',*HEAD[:-1]],
      [[order.upper(),label(a),*metrics(next(r for r in ALL if r['arm']==a and r['order']==order),False)] for order in ['dfs','frontier'] for a in ['plain','masked','grpo_pt']],alignment='llrrrrr')
trade=['frozen_official','fullg_pt','post_pt','grid_qwen_fullg_wd001_do005','direct_m','grid_qwen_fullg_wd010_do010','qwen_regularized_1000']
table('table3_tradeoff.tex','Reference sensitivity and EOS-suppressed continuation from 64 shared starting bricks, three runs (192 continuations). Length excludes the starting brick.',
      ['Model',r'$\Delta$ log-odds','Valid length'],[[label(a),num(DATA[a].get('delta_log_odds')),metrics(DATA[a])[-1]] for a in trade])
order=list(dict.fromkeys(['frozen_official','post_pt','fullg_pt','plain','masked','grpo_pt','direct_m','grid_qwen_fullg_wd001_do005',*META['table4_order'],*DATA]))
for index in range(0,len(order),20):
    table(f'table4_all_{index//20+1}.tex',NOTE+' Valid length uses 192 single-brick continuations per model.',
        ['Model',r'$\Delta$ log-odds','Log-odds orig.','Log-odds stretch.',*HEAD[2:]],
        [[label(a),num(DATA[a].get('delta_log_odds')),num(DATA[a].get('log_odds',{}).get('original')),num(DATA[a].get('log_odds',{}).get('stretched')),*metrics(DATA[a])[1:]] for a in order[index:index+20]])
def interval(v,ci,d=3):return '--' if v is None else f'{v:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]'
for index in range(0,len(order),20):
    rows=[]
    for a in order[index:index+20]:
        r=DATA[a];cs=r.get('completion_ci95',{});v=[label(a),interval(r.get('delta_log_odds'),r.get('delta_ci95',[0,0]),2)]
        for key in ['pose_f1','success_at_4_percent']:
            for c in ['original','stretched']:v.append(interval(r.get(key,{}).get(c),cs.get(c,{}).get(key,[0,0]),3 if key=='pose_f1' else 1))
        rows.append(v)
    table(f'table5_intervals_{index//20+1}.tex',r'95\% paired-work bootstrap intervals (10,000 resamples). Each work is averaged over three decoding seeds before resampling.',HEAD[:-1],rows)
def enriched(spec):
    r=DATA[spec['weight_arm']];r2=dict(spec);ci=r.get('delta_ci95',[np.nan,np.nan])
    r2['completion']={'delta_log_odds':{'mean':r.get('delta_log_odds',np.nan),'ci95_low':ci[0],'ci95_high':ci[1]}}
    g=r.get('generation',{}).get('no_eos',{}).get('valid_length')
    r2['no_eos']=None if not g else {'mean':g['mean'],'ci95':g['ci95_starter_bootstrap'],'samples':192}
    return r2
grid=[enriched(s) for s in META['regularization']]
table('table6_regularization.tex',NOTE+' Rows retain the recorded checkpoint steps; they are not selected on the new test scores.',
      ['Initialization','WD','Dropout','Step',*HEAD[1:]],
      [[r['backbone'],num(r['weight_decay']),num(r['dropout']),str(r['step']),*metrics(DATA[r['weight_arm']])] for r in sorted(grid,key=lambda r:(r['backbone'],r['weight_decay'],r['dropout']))]
      +[['Qwen (additional)',num(r['weight_decay']),num(r['dropout']),str(r['step']),*metrics(DATA[r['weight_arm']])] for r in META['additional_qwen_checkpoints']],alignment='lrrrrrrrrr')
study=[enriched(s) for s in META['learning_and_supervision']]
lr={};schedules={}
for model in ['BrickNet','Qwen']:
    candidates=[r for r in study if r['backbone'].lower()==model.lower()]
    lr[model]=sorted([r for r in candidates if r['supervision']=='full_g'],key=lambda r:r['learning_rate'])
    schedules[model]=[next(r for r in candidates if r['supervision']==objective and (objective!='full_g' or 'center' in r['arm'])) for objective in ['full_g','mixed_3g_1m','g_then_m','m_only']]
table('table7_learning_rate.tex',NOTE,['Initialization','Learning rate',*HEAD[1:]],
      [[m,f"{r['learning_rate']:.5g}",*metrics(DATA[r['weight_arm']])] for m in lr for r in lr[m]],alignment='llrrrrrr')
def current_dev(r):
    checkpoint=checkpoint_path(DATA[r['weight_arm']]['checkpoint']);path=checkpoint.parent/'metrics.jsonl'
    if not path.exists():return '--','--'
    found=[x for x in rows_json(path) if x.get('step')==r['step'] and 'dev'in x]
    if not found:return '--','--'
    d=found[-1]['dev'];return num(d.get('G'),3),num(d.get('M'),3)
def rows_json(path):
    records=[__import__('json').loads(l) for l in path.read_text().splitlines() if l.strip()]
    for r in records:
        r.setdefault('step',r.get('optimizer_step',0))
        if isinstance(r.get('loss'),(float,int)):r['loss']={'G':r['loss']}
        if 'dev'in r and 'mean'in r['dev']:r['dev'].setdefault('G',r['dev']['mean'])
    return records
schedule_names={'full_g':'Full-G','mixed_3g_1m':'Interleaved 75:25','g_then_m':'375G then 125M','m_only':'M-only'}
table('table8_supervision.tex',NOTE,['Initialization','Schedule','Dev-G','Dev-M',*HEAD[1:]],
      [[m,schedule_names[r['supervision']],*current_dev(r),*metrics(DATA[r['weight_arm']])] for m in schedules for r in schedules[m]],alignment='llrrrrrrrr')
spec=importlib.util.spec_from_file_location('hp',CODE/'build_hyperparameter_appendix.py');hp=importlib.util.module_from_spec(spec);spec.loader.exec_module(hp)
hp.LABELS['valid']='Valid length (new bricks)'
hp.regularization_plot(grid,FIG/'regularization_grid.pdf');hp.study_plot(lr,schedules,FIG/'learning_rate_curriculum.pdf')
# Additional full grids for the newly defined Success@4 and matched Pose F1.
for field,title,scale in [('success_at_4_percent','Success@4 (%)',100),('pose_f1','Pose F1',1)]:
    fig,axes=plt.subplots(2,2,figsize=(8,5),layout='constrained')
    for i,m in enumerate(['BrickNet','Qwen']):
        settings={(s['weight_decay'],s['dropout']):DATA[s['weight_arm']] for s in grid if s['backbone']==m}
        for j,c in enumerate(['original','stretched']):
            vals=np.array([[settings[wd,do].get(field,{}).get(c,np.nan) for do in [.05,.10,.15]] for wd in [.01,.05,.10]])
            ax=axes[i,j];im=ax.imshow(vals,vmin=0,vmax=scale,cmap='Blues');ax.set_title(m+' '+c+' '+title,fontsize=10)
            ax.set_xticks(range(3),['.05','.10','.15']);ax.set_yticks(range(3),['.01','.05','.10']);ax.set_xlabel('LoRA dropout');ax.set_ylabel('Weight decay')
            for (y,x),v in np.ndenumerate(vals):ax.text(x,y,f'{v:.1f}' if scale==100 else f'{v:.3f}',ha='center',va='center',color='white' if v>.6*scale else 'black')
    fig.savefig(FIG/(field+'_grid.pdf'));fig.savefig(FIG/(field+'_grid.png'),dpi=170);plt.close(fig)
if all(DATA[a]['state']=='complete' for a in trade+['qwen_order_plain','direct_g']):
    spec=importlib.util.spec_from_file_location('tradeplot',CODE/'plot_updated_icl_iwl.py');tradeplot=importlib.util.module_from_spec(spec);spec.loader.exec_module(tradeplot)
    records={a:{'delta_log_odds':r.get('delta_log_odds'),'no_eos':{'valid':r.get('generation',{}).get('no_eos',{}).get('valid_length',{}).get('mean'),'samples':192}} for a,r in DATA.items()}
    records['direct_g']=records['grid_qwen_fullg_wd001_do005']
    tradeplot.plot(records,FIG/'icl_iwl_tradeoff.pdf')
# Training loss curves, when local training logs are present.
history=[];curves={}
for a,r in DATA.items():
    cp=checkpoint_path(r['checkpoint']);log=cp.parent/'metrics.jsonl'
    recs=[]
    if log.exists():recs=rows_json(log)
    elif (cp/'trainer_state.json').exists():
        log=cp/'trainer_state.json'
        for e in read(log).get('log_history',[]):
            if 'loss'in e:recs.append({'step':e['step'],'event':'train','loss':{'G':e['loss']}})
            if 'eval_loss'in e:recs.append({'step':e['step'],'event':'dev','dev':{'G':e['eval_loss']}})
    if recs:
        curves[a]=recs
        for e in recs:
            if e.get('event')=='train':
                for metric,v in e.get('loss',{}).items():history.append({'arm':a,'step':e['step'],'metric':'train_'+metric,'value':v,'source':str(log)})
            if 'dev'in e:
                for metric,v in e['dev'].items():history.append({'arm':a,'step':e['step'],'metric':'dev_'+metric,'value':v,'source':str(log)})
if history:
    with (OUT/'loss_history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.2),layout='constrained')
    for a,color in [('grid_qwen_fullg_wd001_do005','#2b6f99'),('grid_qwen_fullg_wd010_do010','#d47a2f'),('qwen_regularized_1000','#157f79')]:
        train=[(e['step'],e['loss']['G']) for e in curves.get(a,[]) if e.get('event')=='train' and 'G'in e.get('loss',{})]
        dev=[(e['step'],e['dev']['G']) for e in curves.get(a,[]) if 'dev'in e and e['step']>0]
        if train:
            x,y=np.array(train).T;window=min(50,len(y));xs=x[window-1:];ys=np.convolve(y,np.ones(window)/window,'valid');visible=xs>=250
            axes[0].plot(xs[visible],ys[visible],label=label(a).replace('\\',''),color=color)
        if dev:axes[1].plot(*np.array(dev).T,'o-',ms=3,color=color)
    for ax,title in zip(axes,['Training cross-entropy','Development cross-entropy']):ax.set(title=title,xlabel='Optimizer step',ylabel='Cross-entropy');ax.grid(alpha=.2)
    axes[0].legend(fontsize=6);fig.savefig(FIG/'regularization_curves.pdf');fig.savefig(FIG/'regularization_curves.png',dpi=170);plt.close(fig)
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(FIG/'all_training_losses.pdf') as document:
        for a,events in curves.items():
            fig,axes=plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
            train=[(e['step'],float(np.mean(list(e['loss'].values())))) for e in events if e.get('event')=='train' and e.get('loss')]
            dev=[(e['step'],e['dev'].get('objective',e['dev'].get('G'))) for e in events if 'dev'in e and e['dev'].get('objective',e['dev'].get('G')) is not None]
            if train:
                x,y=np.array(train).T;window=min(50,len(y));axes[0].plot(x[window-1:],np.convolve(y,np.ones(window)/window,'valid'))
            if dev:axes[1].plot(*np.array(dev).T,'o-',ms=3)
            for ax,title in zip(axes,['Training loss (up to 50-step mean)','Development loss']):ax.set(title=title,xlabel='Update',ylabel='Cross-entropy');ax.grid(alpha=.2)
            fig.suptitle(a,fontsize=10);document.savefig(fig);plt.close(fig)

tex=[r'\documentclass{article}',r'\usepackage[a4paper,margin=1.4cm]{geometry}',
     r'\usepackage{graphicx,booktabs,amsmath,float}',r'\begin{document}']
for file in sorted(TABLE.glob('*.tex')):
    tex += [r'\input{tables/'+file.name+'}',r'\clearpage']
for file in sorted(FIG.glob('*.pdf')):
    if file.name != 'all_training_losses.pdf':
        tex += [r'\begin{figure}[H]\centering\includegraphics[width=\linewidth]{fig/'+file.name+r'}\end{figure}',r'\clearpage']
tex += [r'\end{document}']
(OUT/'paper_tables_figures.tex').write_text('\n'.join(tex),encoding='utf-8')
print('Paper tables and figures:', OUT, flush=True)
