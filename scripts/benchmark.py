"""Reproducible controlled leakage benchmark for SplitReplay."""
from __future__ import annotations
import argparse, hashlib, io, json, platform, os, urllib.request
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from app.audit import audit, demo_data, load_csv

SEEDS = (42,43,44,45,46)

def split_rows(df, seed):
    df=df.copy(); _, test=train_test_split(np.arange(len(df)),test_size=.25,random_state=seed,stratify=df.label)
    df['partition']='train'; df.loc[test,'partition']='test'; return df

def digits(seed, contaminated):
    x,y=load_digits(return_X_y=True,as_frame=True)
    df=split_rows(x.astype(int).assign(label=y.astype(int)),seed)
    if contaminated:
        copies=df[df.partition.eq('train')].sample(200,random_state=seed+100).assign(partition='test')
        df=pd.concat([df,copies],ignore_index=True)
    return df

def cancer(seed, contaminated):
    df=split_rows(load_breast_cancer(as_frame=True).frame.rename(columns={'target':'label'}),seed)
    if contaminated: df['post_outcome_code']=df.label.map({0:'review_A',1:'review_B'})
    return df

def eeg(seed, clean):
    df=demo_data()
    if not clean: return split_rows(df,seed)
    _,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(df,df.label,groups=df.subject_id))
    df['partition']='train'; df.loc[test,'partition']='test'; return df

def temporal(seed):
    rng=np.random.default_rng(113); n=600; signal=rng.normal(size=n)
    return split_rows(pd.DataFrame({'event_time':pd.date_range('2020-01-01',periods=n,freq='h').astype(str),'signal':signal,'noise':rng.normal(size=n),'label':(signal+rng.normal(0,.25,n)>0).astype(int)}),seed)

def oracle(df,roles):
    train,test=df.partition.eq('train'),df.partition.eq('test')
    cols=[c for c in df.columns if c not in {'partition','label',roles.get('group'),roles.get('time')}]
    patterns=set(df.loc[train,cols].itertuples(index=False,name=None))
    expected={'DUP-01':sum(row in patterns for row in df.loc[test,cols].itertuples(index=False,name=None))}
    if 'group' in roles: expected['GRP-01']=len(set(df.loc[train,roles['group']])&set(df.loc[test,roles['group']]))
    if 'time' in roles:
        t=pd.to_datetime(df[roles['time']],utc=True); expected['TIM-01']=int((t[test]<=t[train].max()).sum())
    return expected

VOICE_URLS = (
    'https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data',
    'https://raw.githubusercontent.com/chaitanyabaranwal/ParkinsonAnalysis/3e9f459ee12a51555f97fcf5b8cd5cf0ca6bfe2e/parkinsons.csv',
)


def load_voice(path=None):
    """Load the public UCI voice table; verify its shape and recording IDs."""
    if path is not None:
        raw = path.read_bytes()
        source = str(path)
    else:
        failures = []
        for url in VOICE_URLS:
            try:
                with urllib.request.urlopen(url, timeout=25) as response:
                    raw = response.read(2 * 1024 * 1024 + 1)
                if len(raw) > 2 * 1024 * 1024:
                    raise ValueError('Voice dataset exceeds size limit')
                source = url
                if url == VOICE_URLS[1]:
                    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\x00' + raw).hexdigest()
                    if blob != 'feea29121cb9d21b011fcf91ad6d0645e050a354':
                        raise ValueError('Mirror Git blob checksum mismatch')
                break
            except (OSError, ValueError) as exc:
                failures.append(str(exc))
        else:
            raise RuntimeError('Public voice dataset unavailable: ' + '; '.join(failures))
    df = pd.read_csv(io.BytesIO(raw), dtype={'name': str})
    if df.shape != (195, 24) or set(df.status.unique()) != {0, 1} or df.name.duplicated().any():
        raise ValueError('Unexpected voice dataset structure')
    subject = df.name.str.extract(r'^phon_R\d+_(S\d+)_\d+$', expand=False)
    if subject.isna().any() or subject.nunique() not in (31, 32):
        raise ValueError('Unrecognized recording IDs')
    if df.groupby(subject).status.nunique().max() != 1:
        raise ValueError('Inconsistent subject labels')
    data = df.drop(columns='name').rename(columns={'status':'label'}).assign(subject_id=subject)
    meta = {'source':source, 'sha256':hashlib.sha256(raw).hexdigest(), 'rows':len(data), 'subject_codes':int(subject.nunique()), 'features':22, 'reference':'https://archive.ics.uci.edu/dataset/174/parkinsons'}
    return data, meta


def joint_case(seed):
    df = demo_data().copy()
    # Link distinct entities of the same class with exact feature copies.
    features = [c for c in df if c not in ('subject_id','label')]
    ids = df[['subject_id','label']].drop_duplicates().sort_values('subject_id')
    for _, group in ids.groupby('label'):
        chosen = group.subject_id.tolist()[:6]
        for a,b in zip(chosen[::2],chosen[1::2]):
            source = df.index[df.subject_id.eq(a)][0]
            target = df.index[df.subject_id.eq(b)][0]
            df.loc[target,features] = df.loc[source,features].to_numpy()
    return split_rows(df,seed)


def run(out, *, extended=False, voice_path=None):
    out.mkdir(parents=True,exist_ok=True); (out/'datasets').mkdir(exist_ok=True); (out/'reports').mkdir(exist_ok=True)
    cases={'digits_clean':(lambda s:digits(s,False),{'strategy':'duplicate'}),'digits_duplicates':(lambda s:digits(s,True),{'strategy':'duplicate'}),'cancer_clean':(lambda s:cancer(s,False),{'strategy':'duplicate'}),'cancer_proxy':(lambda s:cancer(s,True),{'strategy':'duplicate'}),'eeg_group_random':(lambda s:eeg(s,False),{'strategy':'group','group':'subject_id'}),'eeg_group_clean':(lambda s:eeg(s,True),{'strategy':'group','group':'subject_id'}),'time_random':(temporal,{'strategy':'time','time':'event_time'})}
    results=[]; checks=[]; errors=[]; manifest=[]; sources={}
    if extended:
        cases['eeg_joint']=(joint_case, {'strategy':'joint','group':'subject_id'})
        try:
            voice, sources['parkinsons']=load_voice(voice_path)
            cases['parkinsons_group']=(lambda seed:split_rows(voice, seed), {'strategy':'group','group':'subject_id'})
            print('VOICE_SOURCE',json.dumps(sources['parkinsons']),flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({'case':'parkinsons_group','seed':None,'error':str(exc)})
            print('VOICE_UNAVAILABLE',str(exc),flush=True)
    for name,(factory,roles) in cases.items():
        for seed in SEEDS:
            try:
                df=factory(seed); payload=df.to_csv(index=False).encode()
                if seed==42:
                    (out/'datasets'/f'{name}.csv').write_bytes(payload)
                    manifest.append({'case':name,'rows':len(df),'columns':len(df.columns),'sha256':hashlib.sha256(payload).hexdigest(),'roles':{'target':'label','split':'partition',**roles}})
                start=perf_counter(); r=audit(load_csv(payload),target='label',split='partition',seed=seed,**roles); elapsed=perf_counter()-start
                f={v['id']:v for v in r['findings']}; raw=pd.read_csv(io.BytesIO(payload),dtype=str,keep_default_na=False)
                for key,count in oracle(raw,roles).items(): checks.append({'case':name,'seed':seed,'check':key,'expected':count,'observed':f[key]['count'],'pass':count==f[key]['count']})
                enforced={'group':['GRP-01'],'time':['TIM-01'],'duplicate':['DUP-01'],'joint':['GRP-01','DUP-01']}[roles['strategy']]
                for key in enforced:
                    checks.append({'case':name,'seed':seed,'check':key+'_remaining','expected':0,'observed':f[key]['remaining'],'pass':f[key]['remaining']==0})
                if name.startswith('cancer'):
                    detected=any(c['column']=='post_outcome_code' for c in r['target_candidates']); checks.append({'case':name,'seed':seed,'check':'injected_proxy','expected':name=='cancer_proxy','observed':detected,'pass':detected==(name=='cancer_proxy')})
                row={'case':name,'seed':seed,'rows':len(df),'elapsed_seconds':elapsed}
                for part in ('original','alternative'):
                    for key in ('accuracy','balanced_accuracy','macro_f1','test_rows'): row[part+'_'+key]=r[part][key]
                    for key in ('duplicate_test_rows','group_overlap','time_violations'): row[part+'_'+key]=r[part]['evidence'][key]
                row['target_candidates']=','.join(c['column'] for c in r['target_candidates']); results.append(row)
                if seed==42: (out/'reports'/f'{name}.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
                print(name,seed,round(row['original_accuracy'],4),round(row['alternative_accuracy'],4),round(elapsed,3),flush=True)
            except Exception as exc:
                errors.append({'case':name,'seed':seed,'error':str(exc)}); print('ERROR',name,seed,exc,flush=True)
    pd.DataFrame(results).to_csv(out/'results.csv',index=False); pd.DataFrame(checks).to_csv(out/'checks.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'python':platform.python_version(),'scikit_learn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__,'seeds':SEEDS,'datasets':manifest,'sources':sources,'git_sha':os.getenv('GITHUB_SHA'),'errors':errors},indent=2),encoding='utf-8')
    print('CHECKS',sum(c['pass'] for c in checks),len(checks),'ERRORS',len(errors))
    if errors or not all(c['pass'] for c in checks): raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('benchmark-output')); p.add_argument('--extended',action='store_true'); p.add_argument('--voice-path',type=Path); args=p.parse_args(); run(args.out, extended=args.extended, voice_path=args.voice_path)
