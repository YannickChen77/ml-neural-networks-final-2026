"""Reproduce question 4. Run: python experiment.py --data ../附件1/回归预测.xlsx"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, json, sys, hashlib, warnings, platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import __version__ as skver
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

def prep(drug=True, scale=True):
    numeric=Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler() if scale else 'passthrough')])
    cols=[('numeric',numeric,list(range(30)))]
    if drug:
        cols.append(('drug',Pipeline([('fill',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),[30]))
    return ColumnTransformer(cols)

def model(name, seed=42, drug=True, scale=True):
    if name=='RF': est=RandomForestRegressor(random_state=seed,n_jobs=1)
    elif name=='MLP':
        # Internal 10% early-stopping split is made from the fitting fold only.
        est=TransformedTargetRegressor(regressor=MLPRegressor(activation='relu',solver='adam',batch_size=32,max_iter=1500,early_stopping=True,validation_fraction=.1,n_iter_no_change=50,tol=1e-5,random_state=seed),transformer=StandardScaler())
    elif name=='KRR': est=TransformedTargetRegressor(regressor=KernelRidge(kernel='rbf'),transformer=StandardScaler())
    elif name=='Ridge': est=Ridge()
    else: est=DummyRegressor()
    return Pipeline([('prep',prep(drug,scale)),('model',est)])

GRIDS={
 'RF':{'model__n_estimators':[200,500],'model__max_depth':[None,8],'model__min_samples_leaf':[1,3,6]},
 'MLP':{'model__regressor__hidden_layer_sizes':[(32,),(64,32)],'model__regressor__alpha':[.0001,.01],'model__regressor__learning_rate_init':[.001,.003]},
 'KRR':{'model__regressor__alpha':[.01,.1,1,10],'model__regressor__gamma':[.001,.01,.1]},
 'Ridge':{'model__alpha':[.1,1,10,100]}, 'Mean':{}
}

def metrics(y,p):
    e=p-y; sq=e**2
    return dict(MSE=float(sq.mean()),RMSE=float(np.sqrt(sq.mean())),MAE=float(np.abs(e).mean()),R2=float(r2_score(y,p)),SSE_relative=float(sq.sum()/np.square(y).sum()),SST_relative=float(sq.sum()/np.square(y-y.mean()).sum()),error_mean=float(e.mean()),error_variance=float(e.var()),squared_error_mean=float(sq.mean()),squared_error_variance=float(sq.var()),individual_relative_squared_mean=float(np.mean(sq/y**2)) if np.all(y!=0) else None,individual_relative_squared_variance=float(np.var(sq/y**2)) if np.all(y!=0) else None)

def run(data,out):
    out.mkdir(parents=True,exist_ok=True)
    tr=pd.read_excel(data,sheet_name=0,header=None); te=pd.read_excel(data,sheet_name=1,header=None)
    assert tr.shape==(550,32) and te.shape==(137,32)
    assert not tr.iloc[:,-1].isna().any() and not te.iloc[:,-1].isna().any()
    X=tr.iloc[:,:31]; y=tr.iloc[:,31].to_numpy(float)
    audit={'train_shape':list(tr.shape),'test_shape':list(te.shape),'train_missing':int(tr.isna().sum().sum()),'test_missing':int(te.isna().sum().sum()),'train_duplicate_rows':int(tr.duplicated().sum()),'test_duplicate_rows':int(te.duplicated().sum()),'overlap_full_rows':int(te.merge(tr.drop_duplicates(),how='inner').shape[0]),'train_drug_counts':{str(k):int(v) for k,v in X[30].value_counts().sort_index().items()},'test_drug_counts':{str(k):int(v) for k,v in te[30].value_counts().sort_index().items()},'train_y_summary':tr[31].describe().to_dict(),'test_y_summary':te[31].describe().to_dict(),'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest()}
    cv=KFold(n_splits=5,shuffle=True,random_state=42)
    folds=np.full(len(X),-1)
    for f,(_,v) in enumerate(cv.split(X)): folds[v]=f
    pd.DataFrame({'train_row_1based':np.arange(1,len(X)+1),'validation_fold':folds}).to_csv(out/'folds.csv',index=False)
    selected={}; cvrows=[]; best={}
    for name in GRIDS:
        print('CV',name,flush=True)
        search=GridSearchCV(model(name),GRIDS[name],scoring='neg_mean_squared_error',cv=cv,n_jobs=1,return_train_score=True,error_score='raise')
        search.fit(X,y)
        df=pd.DataFrame(search.cv_results_);df['model']=name;cvrows.append(df)
        selected[name]={'params':search.best_params_,'cv_MSE':float(-search.best_score_),'cv_fold_std':float(df.loc[search.best_index_,'std_test_score'])}
        best[name]=search.best_params_
    pd.concat(cvrows,ignore_index=True).to_csv(out/'cv_results.csv',index=False)
    # All ablations are judged solely on training-set CV, using locked full-model hyperparameters.
    ab=[]
    for name in ['RF','MLP','KRR']:
        variants=[('no_drug',False,True)]
        if name=='MLP': variants += [('no_scaling',True,False),('one_hidden_layer',True,True),('two_hidden_layers',True,True)]
        for label,drug,scale in variants:
            est=model(name,drug=drug,scale=scale).set_params(**best[name])
            if label=='one_hidden_layer':est.set_params(model__regressor__hidden_layer_sizes=(32,))
            if label=='two_hidden_layers':est.set_params(model__regressor__hidden_layer_sizes=(64,32))
            scores=-cross_val_score(est,X,y,cv=cv,scoring='neg_mean_squared_error',error_score='raise')
            ab.append({'model':name,'variant':label,'cv_MSE':float(scores.mean()),'cv_fold_std':float(scores.std())})
    pd.DataFrame(ab).to_csv(out/'ablation.csv',index=False)
    (out/'locked_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf8')
    # Test labels enter evaluation only after the selection file has been persisted.
    Xt=te.iloc[:,:31]; yt=te.iloc[:,31].to_numpy(float)
    records=[]; pred=pd.DataFrame({'test_row_1based':np.arange(1,len(yt)+1),'y_true':yt})
    for name in GRIDS:
        for seed in ([42,2026,3407] if name in ['RF','MLP','KRR'] else [42]):
            est=model(name,seed=seed).set_params(**best[name]);est.fit(X,y);p=est.predict(Xt)
            rec={'model':name,'seed':seed,**metrics(yt,p)}
            if name=='MLP':rec['epochs']=int(est.named_steps['model'].regressor_.n_iter_)
            records.append(rec);pred[f'{name}_{seed}']=p
            print('TEST',name,seed,rec['MSE'],flush=True)
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    (out/'environment.json').write_text(json.dumps({'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':skver},indent=2),encoding='utf8')
    # Core arithmetic and leakage guardrails.
    assert (folds>=0).all() and len(pred)==137 and np.isfinite(pred.to_numpy()).all()
    for r in records:
        p=pred[f"{r['model']}_{r['seed']}"]
        assert np.isclose(mean_squared_error(yt,p),r['MSE'])
        assert np.isclose(r['SST_relative'],1-r['R2'])
    print('Complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'附件1'/'回归预测.xlsx');ap.add_argument('--out',type=Path,default=Path(__file__).parent/'results');a=ap.parse_args()
    with threadpool_limits(limits=1):run(a.data,a.out)
