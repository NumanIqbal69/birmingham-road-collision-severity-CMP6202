# Documentation revised with OpenAI Codex, 6 December 2026.
# Comments/docstrings only; executable AST verified against the repository baseline.
# ChatGPT assisted implementation; verify and acknowledge assistance accurately.

from pathlib import Path
import os, sys, zipfile, hashlib, importlib.metadata
IN_COLAB = Path('/content').is_dir()
USE_GOOGLE_DRIVE = False  # Set True only for MyDrive/CMP6202.
if IN_COLAB:
    base = Path('/content')
    archive = base / 'CMP6202_Final.zip'
    if USE_GOOGLE_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
        archive = base / 'drive/MyDrive/CMP6202/CMP6202_Final.zip'
    PROJECT = base / 'CMP6202_Final'
    if not (PROJECT/'data').is_dir():
        if not archive.is_file():
            if USE_GOOGLE_DRIVE:
                raise FileNotFoundError(archive)
            from google.colab import files
            print('Choose CMP6202_Final.zip from your computer.')
            uploaded = files.upload()
            archive = Path('CMP6202_Final.zip').resolve()
            if not archive.is_file():
                raise FileNotFoundError('Upload CMP6202_Final.zip without renaming it.')
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if not (base/member.filename).resolve().is_relative_to(PROJECT.resolve()):
                    raise ValueError('Unexpected archive path: '+member.filename)
            z.extractall(base)
else:
    PROJECT = Path.cwd()
    if not (PROJECT/'data').is_dir(): PROJECT = PROJECT/'CMP6202_Final'
if not (PROJECT/'data').is_dir(): raise FileNotFoundError('Extract CMP6202_Final.zip first.')
os.chdir(PROJECT)
for name in ['numpy','pandas','scikit-learn','xgboost','matplotlib','openpyxl','scipy','IPython']:
    print(name, importlib.metadata.version(name))
print('Project folder:', Path.cwd())


# %%
# Verify original data snapshots.
EXPECTED_SHA256 = {'dft-road-casualty-statistics-collision-2024.csv': '32a78f4662e309160f37b1ea2b82017e85e07b62a022d680da7140e88706a17c', 'dft-road-casualty-statistics-collision-2025.csv': 'e699c19bdb82e47e449b6f3381ac87631865f6a31cef118c9955ba80ca870e2b', 'dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx': '51b08606ef3dad1ae5d4c8726241b022fc8e4bbdc910ef0e5cc2fb92b054fc12', 'dft-road-casualty-statistics-vehicle-2024.csv': '1a60f65f07a44454bc03c63b35d6741f41c9dfbb05a26753406aef8bff4ae6cd', 'dft-road-casualty-statistics-vehicle-2025.csv': 'f1c14a413db6e6aee839d98b5d910535a0654119cdc9f9bbccfc6e408542e498'}
for name, expected in EXPECTED_SHA256.items():
    with (Path('data')/name).open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    if digest != expected: raise ValueError('Source snapshot mismatch: '+name)
    print('Verified SHA-256:', name)


# %%
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, xgboost
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, fbeta_score, average_precision_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve, roc_curve)
from sklearn.inspection import permutation_importance
from IPython.display import display
DATA=Path('data'); OUT=Path('results'); OUT.mkdir(exist_ok=True)
if any(OUT.iterdir()):
    print('Warning: results folder already contains files. Use a fresh runtime or empty results folder for a clean run.')
SEED=42
assert DATA.is_dir(), 'Extract ZIP and change to project directory first.'
versions={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scikit-learn':sklearn.__version__,'xgboost':xgboost.__version__}
print(versions); (OUT/'versions.json').write_text(json.dumps(versions,indent=2))
def table(df,name):
    """Display a result table and export its exact rows as CSV.
    The caller supplies the output stem; no modelling decision is made."""
    df.to_csv(OUT/f'{name}.csv',index=False); display(df)
def plot(name):
    """Save the current project figure, display it, then release it.
    Use the existing output folder and deterministic rendering settings."""
    plt.tight_layout(); plt.savefig(OUT/f'{name}.png',dpi=160,bbox_inches='tight'); plt.show(); plt.close()
checks=[]
def check(name,ok):
    """Assert a named integrity condition and record successful checks.
    Fail immediately instead of exporting evidence after a failed condition."""
    assert bool(ok),name
    checks.append({'check':name,'passed':True})

# %%
prefix='dft-road-casualty-statistics-'
guide=pd.read_excel(DATA/(prefix+'road-safety-open-dataset-data-guide-2025.xlsx'),sheet_name='2024_code_list')
def labels(field):
    """Return the official integer-code labels for one STATS19 field.
    Read the supplied guide snapshot; undocumented codes are handled later."""
    g=guide.loc[guide['field name'].eq(field),['code/format','label']].dropna()
    return {int(k):v for k,v in g.itertuples(index=False,name=None) if str(k).lstrip('-').isdigit() or isinstance(k,(float,int))}
check('Severity codebook',labels('collision_severity')=={1:'Fatal',2:'Serious',3:'Slight'})
cs=[]; vs=[]; audit=[]
for year in [2024,2025]:
    c=pd.read_csv(DATA/f'{prefix}collision-{year}.csv',low_memory=False,dtype={'collision_index':str})
    v=pd.read_csv(DATA/f'{prefix}vehicle-{year}.csv',low_memory=False,dtype={'collision_index':str})
    b=c.loc[c.local_authority_ons_district.eq('E08000025')].copy(); bv=v.loc[v.collision_index.isin(b.collision_index)].copy()
    b['event_date']=pd.to_datetime(b.date,format='%d/%m/%Y',errors='raise')
    check(f'{year} unique collision keys',b.collision_index.is_unique)
    check(f'{year} unique vehicle keys',not bv.duplicated(['collision_index','vehicle_reference']).any())
    check(f'{year} valid labels',b.collision_severity.isin([1,2,3]).all())
    check(f'{year} date consistency',b.event_date.dt.year.eq(year).all())
    check(f'{year} vehicle count agreement',np.array_equal(bv.groupby('collision_index').size().reindex(b.collision_index).to_numpy(),b.number_of_vehicles.to_numpy()))
    audit.append(dict(year=year,national_collisions=len(c),national_vehicles=len(v),local_collisions=len(b),local_vehicles=len(bv),fatal=int(b.collision_severity.eq(1).sum()),serious=int(b.collision_severity.eq(2).sum()),slight=int(b.collision_severity.eq(3).sum())))
    cs.append(b); vs.append(bv)
raw=pd.concat(cs,ignore_index=True).sort_values(['event_date','collision_index']).reset_index(drop=True); veh=pd.concat(vs,ignore_index=True)
check('Cross-year unique collision keys',raw.collision_index.is_unique)
check('Cross-year unique vehicle keys',not veh.duplicated(['collision_index','vehicle_reference']).any())
raw['severe']=raw.collision_severity.isin([1,2]).astype(int)
table(pd.DataFrame(audit),'data_audit')
print('Injury-based reporting:',raw.collision_injury_based.value_counts().to_dict())
pd.DataFrame([{'file':f.name,'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(DATA.iterdir())]).to_csv(OUT/'source_manifest.csv',index=False)

# %%
dev=raw.event_date.lt('2025-07-01'); test=~dev
check('Strict chronological holdout',raw.loc[dev,'event_date'].max()<raw.loc[test,'event_date'].min())
dates=raw.loc[dev,'event_date'].reset_index(drop=True); folds=[]; fs=[]
for start in pd.date_range('2024-07-01','2025-04-01',freq='3MS'):
    end=start+pd.DateOffset(months=3); tr=np.flatnonzero(dates.lt(start)); va=np.flatnonzero(dates.ge(start)&dates.lt(end))
    check(f'Forward fold {start.date()}',dates.iloc[tr].max()<dates.iloc[va].min()); folds.append((tr,va))
    fs.append(dict(start=start.date(),end_exclusive=end.date(),train_n=len(tr),validation_n=len(va)))
table(pd.DataFrame(fs),'folds'); print('Development',dev.sum(),'Holdout',test.sum())

# %%
cats=['first_road_class','road_type','junction_detail','junction_control','pedestrian_crossing','light_conditions','weather_conditions','road_surface_conditions','urban_or_rural_area']
X=pd.DataFrame(index=raw.index)
for f in cats:
    X[f]=raw[f].map(labels(f)).fillna('Missing / undocumented').replace(r'(?i).*unknown.*|.*data missing.*','Missing / unknown',regex=True)
X.loc[raw.junction_detail.eq(0)&raw.junction_control.eq(-1),'junction_control']='Not applicable (no junction)'
X['speed_limit']=raw.speed_limit.where(raw.speed_limit.between(10,70))
tm=pd.to_datetime(raw.time,format='%H:%M',errors='coerce'); hour=tm.dt.hour+tm.dt.minute/60
X['hour_sin']=np.sin(2*np.pi*hour/24); X['hour_cos']=np.cos(2*np.pi*hour/24)
X['month_sin']=np.sin(2*np.pi*(raw.event_date.dt.month-1)/12); X['month_cos']=np.cos(2*np.pi*(raw.event_date.dt.month-1)/12); X['weekend']=raw.event_date.dt.dayofweek.ge(5).astype(int)
context=X.columns.tolist()
v=veh.assign(cycle=veh.vehicle_type.eq(1),motorcycle=veh.vehicle_type.isin([2,3,4,5,23,97]),heavy=veh.vehicle_type.isin([11,20,21,98]),car=veh.vehicle_type.isin([8,9]),unknown=veh.vehicle_type.isin([-1,99])|veh.vehicle_type.isna())
agg=v.groupby('collision_index').agg(vehicle_count=('vehicle_reference','size'),cycle_involved=('cycle','max'),motorcycle_involved=('motorcycle','max'),heavy_vehicle_involved=('heavy','max'),car_involved=('car','max'),unknown_vehicle_type=('unknown','max'))
for f in agg: X[f]=raw.collision_index.map(agg[f]).astype(int)
check('One row per collision',len(X)==len(raw))
check('No outcome or IDs in feature matrix',not set(X)&{'collision_index','collision_severity','severe','number_of_casualties','enhanced_severity_collision','collision_adjusted_severity_serious','did_police_officer_attend_scene_of_accident'})
y=raw.severe; xd=X.loc[dev].reset_index(drop=True); yd=y.loc[dev].reset_index(drop=True); xt=X.loc[test].reset_index(drop=True); yt=y.loc[test].reset_index(drop=True)
table(pd.DataFrame({'feature':X.columns,'type':['categorical' if f in cats else 'numeric' for f in X]}),'feature_dictionary')

# %%
d=raw.loc[dev].reset_index(drop=True)
miss=pd.DataFrame({'feature':xd.columns,'unavailable_n':[int((xd[f].isna()|xd[f].astype(str).str.startswith('Missing')).sum()) for f in xd]}); miss['pct']=100*miss.unavailable_n/len(xd); table(miss.sort_values('pct',ascending=False),'missingness')
fig,ax=plt.subplots(figsize=(6,3.5)); d.collision_severity.map(labels('collision_severity')).value_counts().reindex(['Slight','Serious','Fatal']).plot.bar(ax=ax,rot=0); ax.bar_label(ax.containers[0]); ax.set(ylabel='Collision count',title='Development severity distribution'); plot('01_severity')
for f in ['speed_limit','light_conditions','weather_conditions','road_surface_conditions','cycle_involved','motorcycle_involved','weekend']:
    z=pd.DataFrame({'group':xd[f],'severe':yd}).groupby('group',dropna=False).severe.agg(['size','sum']).reset_index().rename(columns={'size':'n','sum':'severe_n'})
    p=z.severe_n/z.n; den=1+1.96**2/z.n; center=(p+1.96**2/(2*z.n))/den; half=1.96*np.sqrt(p*(1-p)/z.n+1.96**2/(4*z.n**2))/den
    z=z.assign(rate=p,lower=center-half,upper=center+half); table(z,f'eda_{f}'); a=z.loc[z.n.ge(20)].sort_values('rate')
    fig,ax=plt.subplots(figsize=(7,max(2.5,len(a)*.45+1.3))); ax.errorbar(a.rate,np.arange(len(a)),xerr=[a.rate-a.lower,a.upper-a.rate],fmt='o',capsize=3); ax.set_yticks(np.arange(len(a)),[f'{g} (n={k})' for g,k in zip(a.group,a.n)]); ax.axvline(yd.mean(),ls='--',color='gray'); ax.set(xlabel='Serious/fatal proportion (95% Wilson CI)',xlim=(0,1),title=f'Severity by {f.replace("_"," ")}'); plot(f'02_{f}')
monthly=d.groupby(d.event_date.dt.to_period('M')).severe.mean(); fig,ax=plt.subplots(figsize=(8,3)); ax.plot(monthly.index.astype(str),monthly,marker='o'); ax.tick_params(axis='x',rotation=65); ax.set(ylabel='Serious/fatal proportion',title='Monthly development severity'); plot('03_monthly')

# %%
def make(name,params,cols):
    """Construct a fresh preprocessing and classifier pipeline.
    Fit transformations only during pipeline training; apply supplied overrides."""
    models={'Dummy':DummyClassifier(strategy='prior'),'Logistic regression':LogisticRegression(max_iter=1500,random_state=SEED),'Decision tree':DecisionTreeClassifier(random_state=SEED),'Random forest':RandomForestClassifier(n_estimators=80,n_jobs=2,random_state=SEED),'Gradient boosting':GradientBoostingClassifier(random_state=SEED),'XGBoost':XGBClassifier(n_jobs=2,random_state=SEED,eval_metric='logloss',tree_method='hist',verbosity=0)}
    c=[f for f in cols if f in cats]; num=[f for f in cols if f not in cats]
    prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),c),('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)])
    return Pipeline([('prep',prep),('model',models[name].set_params(**params))])
def fit(name,params,weight,cols,a,b):
    """Fit one candidate on the supplied training observations.
    Optional inverse-frequency weights use this training fold only."""
    m=make(name,params,cols)
    if weight:
        w=np.where(b.to_numpy()==1,len(b)/(2*b.sum()),len(b)/(2*(len(b)-b.sum()))); m.fit(a[cols],b,model__sample_weight=w)
    else: m.fit(a[cols],b)
    return m
grids={'Dummy':[{}],'Logistic regression':[{}, {'C':.1}],'Decision tree':[{}, {'max_depth':4,'min_samples_leaf':15}],'Random forest':[{}, {'max_depth':8,'min_samples_leaf':5}],'Gradient boosting':[{}, {'n_estimators':80,'learning_rate':.05,'max_depth':2,'min_samples_leaf':10}],'XGBoost':[{'n_estimators':80,'max_depth':3,'learning_rate':.1},{'n_estimators':100,'max_depth':2,'learning_rate':.05,'reg_lambda':5}]}
records=[]; oofs={}; settings={}; fr=[]
for name,grid in grids.items():
    for i,params in enumerate(grid):
        for weight in ([False] if name=='Dummy' else [False,True]):
            for scope in (['context','enriched'] if name in ['Logistic regression','Gradient boosting'] else ['enriched']):
                cols=context if scope=='context' else X.columns.tolist(); cid=f'{name}|{i}|{int(weight)}|{scope}'; aps=[]; aucs=[]; oof=np.full(len(yd),np.nan)
                for k,(tr,va) in enumerate(folds):
                    m=fit(name,params,weight,cols,xd.iloc[tr],yd.iloc[tr]); pr=m.predict_proba(xd.iloc[va][cols])[:,1]; oof[va]=pr
                    ap=average_precision_score(yd.iloc[va],pr); auc=roc_auc_score(yd.iloc[va],pr); aps.append(ap); aucs.append(auc); fr.append(dict(candidate=cid,fold=k+1,ap=ap,roc_auc=auc))
                records.append(dict(candidate=cid,model=name,setting=i,weighted=weight,scope=scope,mean_ap=np.mean(aps),sd_ap=np.std(aps,ddof=1),mean_roc_auc=np.mean(aucs),params=json.dumps(params))); oofs[cid]=oof; settings[cid]=(name,params,weight,cols)
cv=pd.DataFrame(records).sort_values(['mean_ap','candidate'],ascending=[False,True]); cv.to_csv(OUT/'all_cv_candidates.csv',index=False); pd.DataFrame(fr).to_csv(OUT/'fold_metrics.csv',index=False)
sel=cv.groupby('model',sort=False).head(1).copy(); table(sel,'selected_cv_models'); winner=sel.loc[sel.model.ne('Dummy')].iloc[0].candidate; print('Locked winner:',winner)
abl=cv.loc[cv.model.isin(['Logistic regression','Gradient boosting'])].groupby(['model','scope','weighted'],sort=False).head(1); table(abl,'ablation_cv')
base=cv.loc[cv.setting.eq(0)&~cv.weighted&cv.scope.eq('enriched'),['model','mean_ap']].rename(columns={'mean_ap':'reference_ap'}); comp=sel[['model','mean_ap']].merge(base,on='model'); comp['ap_change']=comp.mean_ap-comp.reference_ap; table(comp,'tuning_comparison')
fig,ax=plt.subplots(figsize=(7,4)); a=sel.sort_values('mean_ap'); ax.barh(a.model,a.mean_ap,xerr=a.sd_ap,capsize=3); ax.set(xlabel='Mean AP ± fold SD',title='Forward-validation comparison'); plot('04_cv')

# %%
thresholds={}; th=[]
for cid in sel.candidate:
    o=oofs[cid]; mask=np.isfinite(o); yy=yd.to_numpy()[mask]; pp=o[mask]; grid=np.linspace(.05,.95,91); scores=[fbeta_score(yy,pp>=t,beta=2,zero_division=0) for t in grid]
    t=.5 if settings[cid][0]=='Dummy' else float(grid[np.flatnonzero(np.isclose(scores,max(scores)))[-1]]); thresholds[cid]=t; th.append(dict(candidate=cid,threshold=t,oof_f2=fbeta_score(yy,pp>=t,beta=2,zero_division=0)))
# Freeze the selection obtained exclusively from development cross-validation.
assert set(thresholds) == set(sel.candidate)
assert winner in thresholds
table(pd.DataFrame(th),'thresholds')
(OUT/'locked_selection.json').write_text(json.dumps({'winner':winner,'thresholds':thresholds},indent=2))
def metrics(y,p,t):
    """Calculate ranking, operating-point and confusion-count metrics.
    Class 1 is serious/fatal; thresholding uses score >= t."""
    h=p>=t; tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,h),balanced_accuracy=balanced_accuracy_score(y,h),precision=precision_score(y,h,zero_division=0),recall=recall_score(y,h,zero_division=0),f1=f1_score(y,h,zero_division=0),f2=fbeta_score(y,h,beta=2,zero_division=0),ap=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),tn=tn,fp=fp,fn=fn,tp=tp)
models={}; probs={}; rows=[]
for cid in sel.candidate:
    name,params,weight,cols=settings[cid]; m=fit(name,params,weight,cols,xd,yd); models[cid]=m
    for split,a,b in [('train',xd,yd),('test',xt,yt)]:
        p=m.predict_proba(a[cols])[:,1]
        if split=='test': probs[cid]=p
        for kind,t in [('default',.5),('locked',thresholds[cid])]: rows.append(dict(candidate=cid,model=name,split=split,threshold_kind=kind,threshold=t,**metrics(b,p,t)))
res=pd.DataFrame(rows); res.to_csv(OUT/'all_train_test_metrics.csv',index=False); final=res.loc[res.split.eq('test')&res.threshold_kind.eq('locked')]; table(final,'test_metrics_locked'); table(res.loc[res.split.eq('train')&res.threshold_kind.eq('locked')],'training_metrics_locked')
print('Holdout n, positives, prevalence:',len(yt),yt.sum(),yt.mean()); print('Locked winner:',winner); display(final.loc[final.candidate.eq(winner)].T)
fig,ax=plt.subplots(figsize=(8,4)); final.set_index('model')[['accuracy','balanced_accuracy','recall','f1']].plot.bar(ax=ax,rot=25); ax.set(ylim=(0,1),ylabel='Score',title='Holdout comparison at locked thresholds'); plot('05_test_metrics')
fig,ax=plt.subplots(figsize=(6,4.5))
for cid,p in probs.items():
    pr,rc,_=precision_recall_curve(yt,p); ax.plot(rc,pr,label=f'{settings[cid][0]} ({average_precision_score(yt,p):.3f})')
ax.axhline(yt.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision',title='Holdout precision–recall curves (AP)'); ax.legend(fontsize=8); plot('06_pr')
fig,ax=plt.subplots(figsize=(6,4.5))
for cid,p in probs.items():
    fpr,tpr,_=roc_curve(yt,p); ax.plot(fpr,tpr,label=f'{settings[cid][0]} ({roc_auc_score(yt,p):.3f})')
ax.plot([0,1],[0,1],ls='--',color='gray'); ax.set(xlabel='False-positive rate',ylabel='True-positive rate',title='Holdout ROC curves'); ax.legend(fontsize=8); plot('07_roc')
for kind,t in [('default',.5),('locked',thresholds[winner])]:
    fig,ax=plt.subplots(figsize=(4.5,4)); ConfusionMatrixDisplay.from_predictions(yt,probs[winner]>=t,labels=[0,1],display_labels=['Slight','Serious/fatal'],colorbar=False,ax=ax); ax.set_title(f'Winner: {kind} threshold ({t:.2f})'); plot(f'08_confusion_{kind}')

# %%
name,params,weight,cols=settings[winner]; m=models[winner]; p=probs[winner]; t=thresholds[winner]
imp=permutation_importance(m,xt[cols],yt,scoring='average_precision',n_repeats=8,random_state=SEED,n_jobs=2); im=pd.DataFrame({'feature':cols,'mean_ap_drop':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean_ap_drop',ascending=False); table(im,'importance')
fig,ax=plt.subplots(figsize=(7,5)); z=im.head(12).sort_values('mean_ap_drop'); ax.barh(z.feature,z.mean_ap_drop,xerr=z.sd); ax.axvline(0,color='gray'); ax.set(xlabel='AP decrease',title='Holdout permutation importance'); plot('09_importance')
e=xt.copy(); e['actual']=yt; e['predicted']=(p>=t).astype(int); er=[]
for f in ['speed_limit','light_conditions','cycle_involved','motorcycle_involved']:
    for g,a in e.groupby(f,dropna=False):
        pos=int(a.actual.sum()); tp=int((a.actual.eq(1)&a.predicted.eq(1)).sum()); er.append(dict(feature=f,group=g,n=len(a),positives=pos,tp=tp,fn=pos-tp,recall=tp/pos if pos>=10 else np.nan))
table(pd.DataFrame(er),'subgroup_errors')
rng=np.random.default_rng(SEED); td=raw.loc[test,'event_date'].reset_index(drop=True); clusters=[np.flatnonzero(td.eq(day)) for day in td.unique()]; boots=[]
for _ in range(300):
    ix=np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))]); b=yt.iloc[ix]
    if b.nunique()==2: boots.append(metrics(b,p[ix],t))
bt=pd.DataFrame(boots); point=metrics(yt,p,t); table(pd.DataFrame([dict(metric=k,estimate=point[k],lower_95=bt[k].quantile(.025),upper_95=bt[k].quantile(.975)) for k in ['ap','roc_auc','accuracy','precision','recall','f1','f2','balanced_accuracy']]),'bootstrap_intervals')
processed=X.copy(); processed.insert(0,'event_date',raw.event_date); processed['severe']=y; processed['split']=np.where(dev,'development','test'); processed.to_csv(OUT/'processed_features.csv',index=False)
pd.DataFrame({'event_date':td,'actual':yt,'score':p,'prediction':(p>=t).astype(int)}).to_csv(OUT/'winner_test_predictions.csv',index=False)
check('Finite bounded holdout scores',all(np.isfinite(q).all() and ((q>=0)&(q<=1)).all() for q in probs.values()))
check('Confusion matrices sum to holdout size',(final[['tn','fp','fn','tp']].sum(axis=1)==len(yt)).all())
check('Identical OOF rows',all(np.array_equal(np.isfinite(q),np.isfinite(oofs[winner])) for q in oofs.values()))
table(pd.DataFrame(checks),'integrity_checks'); print('Passed checks:',len(checks))

# %%
import shutil
export_path = Path(shutil.make_archive(str(PROJECT.parent/'CMP6202_Final_Results'),'zip',root_dir=PROJECT,base_dir='results'))
print('Results ZIP:',export_path)
if IN_COLAB and USE_GOOGLE_DRIVE:
    shutil.copy2(export_path,Path('/content/drive/MyDrive/CMP6202')/export_path.name)
