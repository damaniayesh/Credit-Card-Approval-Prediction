"""Run: python -m creditrisk.train. All artifacts are derived from the existing CSVs."""
import json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, confusion_matrix, brier_score_loss, precision_recall_curve, roc_curve, accuracy_score)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from .data import load_data, FEATURES, NUM, CAT, SEED
from .model_io import save_bundle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts"

def prep():
    return ColumnTransformer([
        ("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),
        ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CAT)])

def metrics(y,p,t):
    pred=p>=t
    cm=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(average_precision=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),
       precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
       f1=f1_score(y,pred,zero_division=0),accuracy=accuracy_score(y,pred),brier=brier_score_loss(y,p),
       tn=int(cm[0]),fp=int(cm[1]),fn=int(cm[2]),tp=int(cm[3]))

def sigmoid_inputs(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def calibrated(model, calibrator, x):
    return calibrator.predict_proba(sigmoid_inputs(model.predict_proba(x)[:,1]))[:,1]

def audit_groups(data, probs, threshold):
    out=[]
    for field in ("CODE_GENDER","AGE_BAND"):
        for label,idx in data.groupby(field,observed=True).indices.items():
            y=data.target.iloc[idx].to_numpy(); p=probs[idx]; pred=p>=threshold
            tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
            out.append(dict(field=field,group=str(label),n=len(y),positives=int(y.sum()),
                recall=float(tp/(tp+fn)) if tp+fn else None,
                fpr=float(fp/(fp+tn)) if fp+tn else None,flag_rate=float(pred.mean()),
                small_sample=bool((tp+fn)<30 or (fp+tn)<30)))
    return out

def sparse_curve(x,y,limit=180):
    ix=np.unique(np.linspace(0,len(x)-1,min(limit,len(x)),dtype=int))
    return [[float(x[i]),float(y[i])] for i in ix]

def main():
    OUT.mkdir(exist_ok=True)
    data,audit=load_data(ROOT)
    x=data[FEATURES]; y=data.target; groups=data.group
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=SEED)
    rest,test=next(outer.split(x,y,groups))
    inner=StratifiedGroupKFold(4,shuffle=True,random_state=SEED+1)
    train_rel,val_rel=next(inner.split(x.iloc[rest],y.iloc[rest],groups.iloc[rest]))
    train,val=rest[train_rel],rest[val_rel]
    split_groups=[set(groups.iloc[i]) for i in [train,val,test]]
    assert not any(a&b for i,a in enumerate(split_groups) for b in split_groups[i+1:])
    print("DATA",audit,flush=True)
    print("SPLITS",[(len(i),int(y.iloc[i].sum())) for i in [train,val,test]],flush=True)
    xt,yt,gt=x.iloc[train],y.iloc[train],groups.iloc[train]
    cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED+2).split(xt,yt,gt))
    candidates=[
      ("Dummy classifier",DummyClassifier(strategy="prior"),{}),
      ("Logistic regression",LogisticRegression(class_weight="balanced",max_iter=1000,random_state=SEED),{"model__C":[.1,1]}),
      ("K-nearest neighbors",KNeighborsClassifier(weights="distance",n_jobs=1),{"model__n_neighbors":[15,35]}),
      ("Random forest",RandomForestClassifier(n_estimators=180,class_weight="balanced_subsample",random_state=SEED,n_jobs=2,min_samples_leaf=5),{"model__max_depth":[8,16]}),
    ]
    try:
        from xgboost import XGBClassifier
        ratio=float((yt==0).sum()/(yt==1).sum())
        candidates.append(("XGBoost",XGBClassifier(n_estimators=160,learning_rate=.08,scale_pos_weight=ratio,random_state=SEED,n_jobs=2,eval_metric="logloss"),{"model__max_depth":[3,5]}))
    except ImportError:
        candidates.append(("Histogram gradient boosting",HistGradientBoostingClassifier(class_weight="balanced",max_iter=150,random_state=SEED),{"model__max_leaf_nodes":[15,31]}))
    fitted={}; comparison=[]
    for name,model,params in candidates:
        start=time.monotonic()
        p=Pipeline([("preprocess",prep()),("model",model)])
        search=GridSearchCV(p,params,scoring="average_precision",cv=cv,n_jobs=1,error_score="raise")
        search.fit(xt,yt)
        fitted[name]=search.best_estimator_
        comparison.append(dict(model=name,cv_ap=float(search.best_score_),params=search.best_params_,
                               cv_std=float(search.cv_results_["std_test_score"][search.best_index_])))
        print(name,round(search.best_score_,4),search.best_params_,round(time.monotonic()-start,1),flush=True)
    champion=max(comparison,key=lambda r:r["cv_ap"])["model"]
    model=fitted[champion]
    oof=cross_val_predict(model,xt,yt,cv=cv,method="predict_proba",n_jobs=1)[:,1]
    calibrator=LogisticRegression(C=1e4,solver="lbfgs").fit(sigmoid_inputs(oof),yt)
    vp=calibrated(model,calibrator,x.iloc[val]); vy=y.iloc[val].to_numpy()
    precision,recall,thresholds=precision_recall_curve(vy,vp)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    threshold=float(thresholds[np.argmax(f1)])
    # Model selection, calibration and threshold are locked before touching test labels.
    testx,testy=x.iloc[test],y.iloc[test].to_numpy()
    probs=calibrated(model,calibrator,testx)
    results=metrics(testy,probs,threshold)
    raw=model.predict_proba(testx)[:,1]
    results["raw_brier"]=float(brier_score_loss(testy,raw))
    for row in comparison:
        rawp=fitted[row["model"]].predict_proba(testx)[:,1]
        row.update(test_ap=float(average_precision_score(testy,rawp)),test_auc=float(roc_auc_score(testy,rawp)))
    pi=permutation_importance(model,testx,testy,scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=1)
    importance=sorted([{"feature":f,"mean":float(m),"std":float(s)} for f,m,s in zip(FEATURES,pi.importances_mean,pi.importances_std)],key=lambda z:z["mean"],reverse=True)
    prp,prr,_=precision_recall_curve(testy,probs); fpr,tpr,_=roc_curve(testy,probs)
    actual,predicted=calibration_curve(testy,probs,n_bins=8,strategy="quantile")
    schema={}
    for f in NUM:
        schema[f]={"type":"number","min":float(xt[f].min()),"max":float(xt[f].max()),"example":float(xt[f].median())}
    for f in CAT:
        schema[f]={"type":"category","options":sorted(xt[f].unique().tolist()),"example":str(xt[f].mode().iloc[0])}
    report=dict(dataset=audit, splits={name:{"rows":len(i),"positive":int(y.iloc[i].sum()),"profiles":groups.iloc[i].nunique()} for name,i in [("train",train),("validation",val),("test",test)]},
      champion=champion,threshold=threshold,validation_f1=float(f1.max()),test=results,comparison=comparison,importance=importance,
      fairness=audit_groups(data.iloc[test],probs,threshold),schema=schema,
      curves={"pr":sparse_curve(prr,prp),"roc":sparse_curve(fpr,tpr),"calibration":sparse_curve(predicted,actual)},
      versions={"python":platform.python_version(),"sklearn":sklearn.__version__,"pandas":pd.__version__,"numpy":np.__version__},seed=SEED)
    save_bundle({"model":model,"calibrator":calibrator,"threshold":threshold,"schema":schema},OUT/"model.joblib")
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("TEST",champion,results,"threshold",threshold,flush=True)

if __name__=="__main__":
    main()
