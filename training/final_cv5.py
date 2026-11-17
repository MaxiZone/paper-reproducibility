"""Freeze median best-IoU CV duration, then five fresh train-all refits. No test access."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
import statistics
from training import comparison as cv
from training import refit

MODEL=refit.MODEL
SEEDS=list(range(1000,1005))
GROUPS=['T1','T2','T3','T4']
PROTOCOL='final_cv5_protocol.json'
REQUIRED=tuple('training/'+p for p in (
    '__init__.py','comparison.py','refit.py','final_cv5.py','models.py',
    'requirements_publication.txt','common/__init__.py','common/data.py','common/metrics.py',
    'common/simple_unet.py','common/torch_models.py','common/torch_training.py'))+(
    'slurm/submit_final_cv5.sh','slurm/train_final_cv5.sbatch','slurm/run_final_cv5.sh')
EVIDENCE_FILES=('cv_run.json','completion.json','publication_protocol.json',
                'model_output/config.json','model_output/history.csv')


def selected_epoch(history,delta):
    if [int(r['epoch']) for r in history]!=list(range(1,len(history)+1)):
        raise ValueError('CV history must be contiguous starting at epoch 1')
    if not history or not math.isfinite(delta) or delta<0:
        raise ValueError('Invalid selection inputs')
    best=-math.inf;epoch=None
    for row in history:
        score=float(row['val_iou'])
        if not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('Invalid validation IoU')
        if score>best+delta:best,epoch=score,int(row['epoch'])
    return epoch,best


def inspect_cv(base,records):
    """Works on original CV leaves or a compact metadata-only evidence snapshot."""
    runs=[];histories=[];base_config=None;folds=cv.make_folds(records)
    for fold in GROUPS:
        for seed in SEEDS:
            leaf=Path(base)/f'fold_{fold}'/f'seed_{seed}'/'cv'
            run=cv.read_json(leaf/'cv_run.json');done=cv.read_json(leaf/'completion.json')
            p=cv.read_json(leaf/'publication_protocol.json');config=cv.read_json(leaf/'model_output/config.json');a=config['args']
            if any(run[k]!=v for k,v in dict(model=MODEL,fold=fold,seed=seed,experiment='bce_tversky').items()) or done['exit_code']!=0:
                raise ValueError('Wrong or failed CV run')
            if cv.sha256(leaf/'publication_protocol.json')!=run['protocol_sha256'] or p['files']!=records:
                raise ValueError('CV protocol/data differ')
            if run['fold_partition']!=next(f for f in folds if f['tool']==fold):
                raise ValueError('Wrong tool-grouped fold')
            if config['model_spec']['name']!=MODEL or a['seed']!=seed or a['threshold']!=.5 or a['loss']!='bce_tversky':
                raise ValueError('Wrong CV model, seed or fixed evaluation threshold')
            cfg={k:a[k] for k in refit.TRAIN_KEYS}
            cfg['num_workers']=a['num_workers']
            if base_config is None:base_config=cfg
            if cfg!=base_config:raise ValueError('The 20 CV training configurations differ')
            with (leaf/'model_output/history.csv').open(encoding='utf-8-sig',newline='') as handle:history=list(csv.DictReader(handle))
            epoch,score=selected_epoch(history,float(a['early_stopping_min_delta']))
            histories.append(history)
            runs.append(dict(fold=fold,seed=seed,epoch=epoch,val_iou=score,stopped_epoch=len(history),
                             min_delta=a['early_stopping_min_delta'],
                             evidence={name:cv.sha256(leaf/name) for name in EVIDENCE_FILES}))
    median=statistics.median(r['epoch'] for r in runs)
    epochs=math.floor(median+.5)  # explicit half-up if a future median is fractional
    if epochs<=base_config['frozen_epochs']:
        raise ValueError('Median leaves no unfrozen training; review CV rather than silently impose a duration')
    if any(len(h)<epochs for h in histories):
        raise ValueError('Cannot derive full LR plan from all 20 histories')
    plans=[]
    for history in histories:
        plans.append([base_config['lr'] if e==1 else base_config['lr']*base_config['unfrozen_lr_factor']
                      if e==base_config['frozen_epochs']+1 else float(history[e-2]['lr']) for e in range(1,epochs+1)])
    if any(not math.isfinite(v) or v<=0 for plan in plans for v in plan):raise ValueError('Invalid CV learning rate')
    plan=[statistics.median(values) for values in zip(*plans)]
    return dict(runs=runs,median_best_epoch=median,epochs=epochs,lr_plan=plan,training_base=base_config)


def prepare(data_root,cv_results,destination,archive=False):
    data_root,cv_results,destination=map(lambda p:Path(p).resolve(),(data_root,cv_results,destination))
    if destination.exists() or (archive and destination.with_suffix('.zip').exists()):raise FileExistsError('Use a new package')
    records=cv.inventory(data_root,'train')
    if len(records)!=130 or len({r['image_sha256'] for r in records})!=130:raise ValueError('Expected 130 unique train pairs')
    source_cv=cv_results/'bce_tversky'/MODEL
    audit=inspect_cv(source_cv,records)
    source=Path(__file__).resolve().parents[1]
    code=[]
    for relative in REQUIRED:
        src=source/relative
        if not src.is_file():raise FileNotFoundError(src)
    for relative in REQUIRED:
        dst=destination/relative;dst.parent.mkdir(parents=True,exist_ok=True)
        content=(source/relative).read_bytes()
        dst.write_bytes(content.replace(b'\r\n',b'\n') if dst.suffix in ('.sh','.sbatch') else content)
        code.append(dict(path=relative,sha256=cv.sha256(dst)))
    for r in records:
        for kind in ('image','mask'):
            dst=destination/r[kind];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(data_root/r[kind],dst)
    for fold in GROUPS:
        for seed in SEEDS:
            relative=Path(f'fold_{fold}')/f'seed_{seed}'/'cv'
            for name in EVIDENCE_FILES:
                dst=destination/'cv_evidence'/relative/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source_cv/relative/name,dst)
    protocol=dict(version=1,stage='cv_median_five_seed_refit',model=MODEL,seeds=SEEDS,threshold=.5,
                  n_train=130,n_val=0,test_used=False,files=records,code_files=code,cv=audit,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  epoch_rule='median of 20 retained best validation-IoU epochs; improvement > min_delta; half-up rounding',
                  lr_rule='per-epoch median of actual LR used in all 20 CV runs; no final validation feedback',
                  initialization='fresh ImageNet encoder and independently seeded decoder; not continuation of CV weights',
                  reporting='evaluate all five final checkpoints on the same 33 test images; mean and sample SD ddof=1 across five seed-level metrics',
                  limitations=['Historical test already inspected and shares physical tools with development; not a new blind confirmatory test.',
                               'Seed SD describes training variability conditional on this test, not population uncertainty or tool variability.',
                               'Epoch count, not optimizer updates, transferred to 130 images; no guarantee of optimal duration.',
                               'No checkpoint/seed/threshold selection using test; no ensemble implicit in mean metrics.'])
    cv.write_json(destination/PROTOCOL,protocol)
    shutil.copy2(source/'docs/FINAL_CV5.md',destination/'LEEME.md')
    verify(destination)
    if archive:shutil.make_archive(str(destination),'zip',root_dir=destination.parent,base_dir=destination.name)
    return protocol


def verify(root):
    root=Path(root).resolve();p=cv.read_json(root/PROTOCOL)
    if (p['version'],p['stage'],p['model'],p['seeds'],p['threshold'],p['n_train'],p['n_val'],p['test_used'])!=(1,'cv_median_five_seed_refit',MODEL,SEEDS,.5,130,0,False):
        raise ValueError('Wrong CV-five-seed protocol')
    if (root/'test').exists():raise ValueError('No test/ allowed in training package')
    if cv.inventory(root,'train')!=p['files']:raise ValueError('Development dataset changed')
    if len(p['files'])!=130 or len({r['image_sha256'] for r in p['files']})!=130:raise ValueError('Expected 130 unique pairs')
    if sorted(r['path'] for r in p['code_files'])!=sorted(REQUIRED):raise ValueError('Wrong runtime dependencies')
    for r in p['code_files']:
        if cv.sha256(cv.safe_path(root,r['path']))!=r['sha256']:raise ValueError('Runtime code changed: '+r['path'])
    if inspect_cv(root/'cv_evidence',p['files'])!=p['cv']:raise ValueError('CV evidence or frozen decision changed')
    return p


def seed_lock(protocol,protocol_hash,seed):
    if seed not in SEEDS:raise ValueError('Seed must be 1000..1004')
    a=dict(protocol['cv']['training_base'])
    a.update(seed=seed,epochs=protocol['cv']['epochs'],threshold=.5,tune_threshold=False,
             early_stopping_patience=0,early_stopping_monitor='val_f2',
             lr_scheduler='none',val_split=None,checkpoint_optimizer_state=False)
    return dict(stage=protocol['stage'],model=MODEL,seed=seed,epochs=a['epochs'],threshold=.5,
                threshold_rule='fixed_0.5_before_five_refits',lr_plan=protocol['cv']['lr_plan'],
                training_config=a,protocol_sha256=protocol_hash,test_used=False,n_train=130,n_val=0)


def train(root,seed,output):
    root,output=Path(root).resolve(),Path(output).resolve();p=verify(root)
    lock=seed_lock(p,cv.sha256(root/PROTOCOL),seed)
    if output.exists():raise FileExistsError('Run already exists; never overwrite')
    output.mkdir(parents=True)
    cv.write_json(output/'seed_lock.json',lock);shutil.copy2(root/PROTOCOL,output/PROTOCOL)
    return refit.train_locked(root,output/'model_output',lock,output/'seed_lock.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__);subs=parser.add_subparsers(dest='action',required=True)
    p=subs.add_parser('prepare')
    for key in ('data-root','cv-results','destination'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--archive',action='store_true')
    for action in ('verify','train'):
        p=subs.add_parser(action);p.add_argument('--root',type=Path,default=Path.cwd())
        if action=='train':p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.action=='prepare':
        p=prepare(a.data_root,a.cv_results,a.destination,a.archive);print(f"Prepared five seeds {SEEDS}, {p['cv']['epochs']} epochs, threshold 0.5; no test.")
    elif a.action=='verify':
        p=verify(a.root);print(f"Verified 130 train pairs, 20 CV records, {p['cv']['epochs']} epochs, 5 seeds; runtime only, no test required.")
    else:return train(a.root,a.seed,a.output)
    return 0

if __name__=='__main__':raise SystemExit(main())
