"""Paired successor to exp_sota_comparison.py / exp_ablation.py.
Historical dataset names, sample limits, active model settings and ablation
operators are retained. The immutable scripts remain the exact historical source.
Optional third-party models are loaded only upon explicit request.
"""
import argparse, csv, hashlib, json, time
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
from itertools import islice
import numpy as np
import ENF_UnimNeuron_Safe as safe_mod
import ENF_UnimNeuron_PA as pa_mod
from .models import ENFUnimSafeEnhanced, ENFUnimPAEnhanced
from .models_conservative import ENFUnimSafeEnhanced as ConservativeSafe
from .protocol import PrefixMinMax, controlled_stream, stream_hash
from .explanations import export_rules

LENGTHS={'Elec2_real':(3000,10000),'CreditCard_real':(3000,5000),
 'Phishing_real':(3000,5000),'Bananas_real':(3000,5000),'ImageSegments_real':(3000,5000),
 'ConceptDrift_Agrawal':(3000,20000),'Agrawal_synth':(5000,20000),
 'RandomRBFDrift_synth':(5000,20000),'Sine_synth':(5000,40000)}
SOTA_DATASETS=[x for x in LENGTHS if x!='ImageSegments_real']
ABLATION_DATASETS=[x for x in LENGTHS if x!='Agrawal_synth']
MODELS=('Safe-original','Safe-corrected','Safe-merge-only','Safe-refresh-only','Safe-Enhanced',
        'PA-original','PA-Enhanced')
OPERATORS=('FULL','FIXED_AND','FIXED_OR','FIXED_COMP','NO_W')
EFS=('ePL','ePL_plus','exTS','Simpl_eTS','eMG')


def river_dataset(name, seed=42, protocol='causal'):
    from river import datasets
    from river.datasets import synth
    if name.endswith('_real'):
        return getattr(datasets,name[:-5])()
    if name=='ConceptDrift_Agrawal':
        first,second=(1,2) if seed==42 else (seed+1,seed+2)
        return synth.ConceptDriftStream(stream=synth.Agrawal(classification_function=0,seed=first),
            drift_stream=synth.Agrawal(classification_function=2 if protocol=='causal' else 0,seed=second),
            seed=seed,position=2500,width=1000)
    if name=='Agrawal_synth':return synth.Agrawal(seed=seed)
    if name=='RandomRBFDrift_synth':
        return synth.RandomRBFDrift(seed_model=seed,seed_sample=seed+1,
            change_speed=.01 if protocol=='causal' else 0.,n_drift_centroids=10 if protocol=='causal' else 0)
    if name=='Sine_synth':return synth.Sine(seed=seed)
    raise ValueError(f'Unknown dataset {name}')


def read_stream(ds,n,prefix):
    rows=list(islice(iter(ds),n))
    if not rows or len(rows)<=prefix:raise ValueError('Stream too short for calibration')
    features=list(rows[0][0]);X=np.array([[r[k] for k in features] for r,_ in rows],dtype=float)
    # Fix mapping using calibration only, or full stream for explicitly leaky historical diagnostic.
    labels=list(dict.fromkeys(y for _,y in (rows[:prefix] if prefix else rows)))
    if len(labels)<2:raise ValueError('Calibration must contain at least two classes; increase --prefix')
    mapping={y:i for i,y in enumerate(labels)}
    if any(y not in mapping for _,y in rows):raise ValueError('New class outside calibration vocabulary; supply longer calibration or declared dataset schema')
    return X,np.array([mapping[y] for _,y in rows],dtype=int),features,[repr(y) for y in labels]


class _ObserveOriginal:
    """Identity-only observation of the original implementation, no policy changes."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.event_counts=Counter()
    def _create_rule(self,*a,**kw):
        old=list(self.rules);before={id(r) for r in old};self.event_counts['creation_attempt']+=1
        super()._create_rule(*a,**kw)
        after={id(r) for r in self.rules};added=bool(after-before)
        self.event_counts['creation_admitted' if added else 'creation_rejected']+=1
        self.event_counts['eviction']+=len(before-after)
    def _maybe_merge_last_rule(self):
        before=len(self.rules);super()._maybe_merge_last_rule();self.event_counts['merge']+=before-len(self.rules)

class OriginalSafe(_ObserveOriginal,safe_mod.EvolvingNeuroFuzzyUnimSafe):pass
class OriginalPA(_ObserveOriginal,pa_mod.EvolvingNeuroFuzzyUnimPA):pass


def make_model(name,d,c,cap,ablation='FULL'):
    # These are the ACTUALLY active historical configuration values; ignored kwargs are not reinterpreted.
    if name=='Safe-original':cls=OriginalSafe; kw={}
    elif name=='Safe-corrected':cls=ConservativeSafe;kw={'event_log_size':0}
    elif name.startswith('Safe-'):
        cls=ENFUnimSafeEnhanced;kw=dict(event_log_size=0,refresh_existing_weights=name!='Safe-merge-only')
        if name=='Safe-refresh-only':kw.update(merge_before_eviction=False,min_rules_for_merge=5,min_support_for_merge=10,min_candidate_support=10)
    elif name=='PA-original':cls=OriginalPA;kw={}
    elif name=='PA-Enhanced':cls=ENFUnimPAEnhanced;kw={'event_log_size':0}
    else:raise ValueError(name)
    kw.update(max_rules=cap,e=.5,act_min_update=.3,dist_safe_factor=3.)
    if name.startswith('Safe-'):
        kw.update(tau_merge=.62,forget_counts=.99,buffer_size_separability=200)
        if cls is ENFUnimSafeEnhanced:
            kw.setdefault('min_rules_for_merge',2);kw.setdefault('min_support_for_merge',2);kw.setdefault('min_candidate_support',1);kw.setdefault('merge_before_eviction',True)
        else:kw.update(min_rules_for_merge=5,min_support_for_merge=10)
    else:kw.update(C=.25)
    if ablation=='NO_W':
        if name.startswith('Safe-'):
            if cls is ENFUnimSafeEnhanced:kw['refresh_existing_weights']=False
            class NoW(cls):
                def _create_rule(self,*a,**k):
                    self.current_feature_weights=np.ones(self.n_features)
                    super()._create_rule(*a,**k)
            cls=NoW
        else:
            class NoW(cls):
                def _create_rule(self,*a,**k):
                    super()._create_rule(*a,**k)
                    for r in self.rules:r.w=np.ones(self.n_features)
            cls=NoW
    return cls(d,c,**kw),kw


@contextmanager
def operator(name):
    original=(safe_mod.unim_aggregate,pa_mod.unim_aggregate)
    if name.startswith('FIXED_'):
        op={'FIXED_AND':np.min,'FIXED_OR':np.max,'FIXED_COMP':np.mean}[name]
        def agg(h,e=.5):return float(op(h)) if len(h) else float(e)
        safe_mod.unim_aggregate=pa_mod.unim_aggregate=agg
    try:yield
    finally:safe_mod.unim_aggregate,pa_mod.unim_aggregate=original


def evaluate(model,X,y,prefix):
    p=np.full(len(y),-1,dtype=int);r=np.zeros(len(y),int)
    start=time.perf_counter()
    for t in range(len(y)):
        if t>=prefix:p[t]=int(model.predict(X[t:t+1])[0])
        model.partial_fit(X[t:t+1],y[t:t+1]);r[t]=model.n_rules_
    return p,r,time.perf_counter()-start


def evaluate_efs(name,X,y,prefix,batch=20):
    # Retain historical fit-per-block and binary threshold; fail visibly rather than hiding errors.
    from evolvingfuzzysystems import eFS
    if set(np.unique(y))!={0,1}:raise ValueError('Historical eFS score threshold supported here only for binary tasks')
    if prefix<1:raise ValueError('eFS requires a nonzero common calibration prefix')
    model=getattr(eFS,name)();p=np.full(len(y),-1,dtype=int);r=np.full(len(y),-1,dtype=int)
    start=time.perf_counter();model.fit(X[:prefix],y[:prefix]);last=prefix
    def nr():
        n=getattr(model,'n_rules',None)
        return int(n()) if callable(n) else int(n) if n is not None else -1
    for t in range(prefix,len(y)):
        z=np.asarray(model.predict(X[t:t+1])).ravel()
        if len(z)!=1 or not np.isfinite(z[0]):raise ValueError('Invalid eFS prediction')
        p[t]=int(z[0]>=.5) if 0<=z[0]<=1 else int(z[0])
        if p[t] not in (0,1):raise ValueError('Invalid eFS binary prediction')
        if t+1-last==batch:model.fit(X[last:t+1],y[last:t+1]);last=t+1
        r[t]=nr()
    return p,r,time.perf_counter()-start


def metrics(y,p):
    recalls=[];f1=[]
    for c in np.union1d(y,p):
        tp=np.sum((y==c)&(p==c));fn=np.sum((y==c)&(p!=c));fp=np.sum((y!=c)&(p==c))
        if tp+fn:recalls.append(tp/(tp+fn))
        f1.append(2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else 0.)
    return dict(accuracy=float(np.mean(y==p)),balanced_accuracy=float(np.mean(recalls)),macro_f1=float(np.mean(f1)))


def plot_curves(path,curves,prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    for name,p,r,y in curves:
        c=(p[prefix:]==y[prefix:]);k=min(200,len(c));roll=np.convolve(c,np.ones(k)/k,'valid')
        ax.plot(np.arange(prefix+k-1,len(y)),roll,label=name,linewidth=1)
    ax.set(xlabel='Observation',ylabel='Rolling accuracy (up to 200 observations)',ylim=(0,1.02))
    ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main(kind='sota'):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['prelim','complete'],default='prelim');ap.add_argument('--protocol',choices=['causal','historical'],default='causal')
    ap.add_argument('--datasets',nargs='+',default=None);ap.add_argument('--seeds',type=int,nargs='+',default=[42]);ap.add_argument('--n',type=int,default=None)
    ap.add_argument('--prefix',type=int,default=200);ap.add_argument('--caps',nargs='+',default=['5']);ap.add_argument('--models',nargs='+',choices=MODELS,default=['Safe-original','Safe-corrected','Safe-Enhanced','PA-original','PA-Enhanced'])
    ap.add_argument('--real-dir',type=Path);ap.add_argument('--out',type=Path,default=Path('results')/kind);ap.add_argument('--efs',action='store_true');ap.add_argument('--no-plots',action='store_true')
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    if args.efs and (kind!='sota' or args.protocol!='causal'):ap.error('--efs only supported for causal SOTA')
    if args.real_dir and args.protocol!='causal':ap.error('local prepared real data use the causal protocol')
    caps=[None if c=='unlimited' else int(c) for c in args.caps];assert all(c is None or c>0 for c in caps)
    datasets=args.datasets or (['Electricity','Occupancy','Metro'] if args.real_dir else SOTA_DATASETS if kind=='sota' else ABLATION_DATASETS)
    records=[];errors=[];streams=[];local={}
    if args.real_dir:
        from prepare_real import load_real,PREFIX
        data,manifest=load_real(args.real_dir);local={name:(X,y,PREFIX) for name,X,y in data};(out/'local_data_manifest.json').write_text(json.dumps(manifest,indent=2))
    for name in datasets:
        for seed in ([args.seeds[0]] if name in local or name.endswith('_real') else args.seeds):
            try:
                prefix=args.prefix if args.protocol=='causal' else 0
                if name in local:
                    X,y,prefix=local[name];features=None;labels=['0','1'];source='prepared chronological local data'
                    if args.n is not None:X,y=X[:args.n],y[:args.n]
                elif name in ('controlled_stationary','controlled_recurring','controlled_abrupt'):
                    raw,y,_=controlled_stream(args.n or 900,seed,name.split('_')[1]);features=['x0','x1'];labels=['0','1'];source='controlled integrity stream'
                    X=PrefixMinMax(prefix).fit(raw).transform(raw) if prefix else (raw-raw.min(0))/np.where(np.ptp(raw,axis=0)>0,np.ptp(raw,axis=0),1.)
                else:
                    raw,y,features,labels=read_stream(river_dataset(name,seed,args.protocol),args.n or LENGTHS[name][args.mode=='complete'],prefix);source='River historical dataset family'
                    X=PrefixMinMax(prefix).fit(raw).transform(raw) if prefix else (raw-raw.min(0))/np.where(np.ptp(raw,axis=0)>0,np.ptp(raw,axis=0),1.)
                if not 0<=prefix<len(y) or not np.isfinite(X).all():raise ValueError('Invalid calibration or nonfinite features')
                h=stream_hash(X,y);streams.append(dict(dataset=name,seed=seed,source=source,sha256=h,n=len(y),prefix=prefix,features=features,labels=labels))
            except Exception as e:
                errors.append(dict(dataset=name,seed=seed,stage='load',error=repr(e)));continue
            curves=[]
            for cap in caps:
                for model_name in args.models:
                    for ab in (OPERATORS if kind=='ablation' else ('FULL',)):
                        if kind=='ablation' and model_name in ('Safe-merge-only','Safe-refresh-only'):continue
                        model,kw=make_model(model_name,X.shape[1],len(labels),cap,ab)
                        try:
                            with operator(ab):p,r,elapsed=evaluate(model,X,y,prefix)
                            key=f'{name}_{seed}_{cap}_{model_name}_{ab}';c=getattr(model,'event_counts',{})
                            rec=dict(dataset=name,seed=seed,cap=cap if cap is not None else 'unlimited',model=model_name,ablation=ab,protocol=args.protocol,n=len(y),prefix=prefix,stream_sha256=h,seconds=elapsed,mean_rules=float(r[prefix:].mean()),final_rules=int(r[-1]),config=json.dumps(kw,sort_keys=True),merges=c.get('merge',0),merge_checks=c.get('merge_check',0) if model_name not in ('Safe-original','PA-original','PA-Enhanced','Safe-corrected') else None,absorbed=c.get('creation_absorbed',0) if model_name not in ('Safe-original','PA-original') else None,rejected=c.get('creation_rejected',0),refreshes=c.get('relevance_refresh',0) if model_name not in ('Safe-original','PA-original','PA-Enhanced') else None,prediction_sha256=hashlib.sha256(p.astype('<i8').tobytes()).hexdigest());rec.update(metrics(y[prefix:],p[prefix:]));records.append(rec)
                            np.savez_compressed(out/(key+'.npz'),prediction=p,rules=r,y=y,prefix=prefix)
                            if hasattr(model,'rule_snapshot') and ab in ('FULL','NO_W'):export_rules(model,out/(key+'_rules.json'))
                            curves.append((f'{model_name}/{cap}/{ab}',p,r,y))
                        except Exception as e:errors.append(dict(dataset=name,seed=seed,model=model_name,cap=cap,ablation=ab,stage='evaluate',error=repr(e)))
            if args.efs:
                for model_name in EFS:
                    try:
                        p,r,elapsed=evaluate_efs(model_name,X,y,prefix);rec=dict(dataset=name,seed=seed,cap='native',model=model_name,ablation='FULL',protocol=args.protocol,n=len(y),prefix=prefix,stream_sha256=h,seconds=elapsed,mean_rules=float(r[prefix:].mean()),final_rules=int(r[-1]),config='{"batch":20}',merges=None,merge_checks=None,absorbed=None,rejected=None,refreshes=None,prediction_sha256=hashlib.sha256(p.astype('<i8').tobytes()).hexdigest());rec.update(metrics(y[prefix:],p[prefix:]));records.append(rec);np.savez_compressed(out/(f'{name}_{seed}_{model_name}.npz'),prediction=p,rules=r,y=y,prefix=prefix);curves.append((model_name,p,r,y))
                    except Exception as e:errors.append(dict(dataset=name,seed=seed,model=model_name,stage='efs',error=repr(e)))
            if curves and not args.no_plots:plot_curves(out/(f'{name}_{seed}_accuracy.png'),curves,prefix)
    if records:
        with (out/'runs.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    (out/'manifest.json').write_text(json.dumps(dict(arguments=vars(args),kind=kind,streams=streams,errors=errors,completed=len(records),scored_predictions=sum(r['n']-r['prefix'] for r in records)),default=str,indent=2))
    print(f'{len(records)} runs, {len(errors)} failures; {out}')
    for e in errors:print(e)
    if errors or not records:raise SystemExit(1)
