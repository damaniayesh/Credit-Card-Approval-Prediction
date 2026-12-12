"""Forecast recorded 30+ day delinquency from an earlier six-month history."""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from xgboost import XGBClassifier

from .data import load_data, FEATURES, SEED
from .train import metrics, calibrated, sigmoid_inputs, audit_groups, sparse_curve
from .model_io import save_bundle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts"
STATUSES = ["X", "C", "0", "1", "2", "3", "4", "5"]
STATUS_LABELS = ["No loan", "Paid off", "1–29 days", "30–59 days", "60–89 days", "90–119 days", "120–149 days", "150+ days"]
LATE = list("12345")


def history_features(history):
    """Use only six ordered observations, oldest first."""
    p = pd.DataFrame(history).reset_index(drop=True)
    if p.shape[1] != 6 or not p.isin(STATUSES).all().all():
        raise ValueError("Provide six valid monthly credit statuses.")
    severity = p.apply(lambda col: col.map({"X": -2, "C": -1, **{str(i): i for i in range(6)}}))
    x = pd.DataFrame(index=p.index)
    for s in STATUSES:
        x["count_" + s] = p.eq(s).sum(axis=1)
    x["past_30plus"] = p.isin(LATE).sum(axis=1)
    x["past_60plus"] = p.isin(list("2345")).sum(axis=1)
    x["max_severity"] = severity.max(axis=1)
    for j in range(6):
        x[f"status_{j}"] = severity.iloc[:, j]
    return x.astype(float)


def prepare(root=ROOT):
    """Freeze group partitions and use an earlier time window for model development."""
    data, _ = load_data(root)
    rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(data[FEATURES], data.target, data.group))
    tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED+1).split(data.iloc[rest][FEATURES], data.iloc[rest].target, data.iloc[rest].group))
    records = pd.read_csv(root / "credit_record.csv", dtype={"STATUS": str})
    assert not records.duplicated(["ID", "MONTHS_BALANCE"]).any()
    parts = {}
    for name, indices, start in [("train", rest[tr], -18), ("validation", rest[va], -12), ("test", test, -12)]:
        cohort = data.iloc[indices].set_index("ID")
        months = list(range(start, start + 12))
        selected = records.loc[records.ID.isin(cohort.index) & records.MONTHS_BALANCE.isin(months)]
        monthly = selected.pivot(index="ID", columns="MONTHS_BALANCE", values="STATUS").reindex(columns=months).dropna()
        monthly = monthly.loc[monthly.iloc[:, :6].ne("X").any(axis=1)]
        x = history_features(monthly.iloc[:, :6])
        y = monthly.iloc[:, 6:].isin(LATE).any(axis=1).astype(int).reset_index(drop=True)
        metadata = cohort.loc[monthly.index, ["group", "CODE_GENDER", "AGE_BAND"]].reset_index()
        metadata["target"] = y
        parts[name] = (x, y, metadata, months)
    group_sets = [set(v[2].group) for v in parts.values()]
    assert not any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:])
    assert parts["train"][3][-1] < parts["test"][3][6]
    return parts


def assess_history(statuses, bundle):
    if not isinstance(statuses, list) or len(statuses) != 6 or any(not isinstance(s, str) or s not in STATUSES for s in statuses):
        raise ValueError("Provide six valid monthly credit statuses.")
    if all(s == "X" for s in statuses):
        raise ValueError("At least one month must have an observed credit status.")
    start = time.perf_counter()
    x = history_features([statuses])
    p = float(calibrated(bundle["model"], bundle["calibrator"], x)[0])
    return {"score": p, "threshold": bundle["threshold"], "flagged": p >= bundle["threshold"],
            "prior_late_months": int(x["past_30plus"].iloc[0]), "elapsed_ms": round((time.perf_counter()-start)*1000, 2)}


def main():
    parts = prepare()
    x, y, meta, _ = parts["train"]
    vx, vy, _, _ = parts["validation"]
    tx, ty, tm, _ = parts["test"]
    print("SPLITS", {k: (len(v[1]), int(v[1].sum()), v[3]) for k, v in parts.items()}, flush=True)
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(x, y, meta.group))
    candidates = [
        ("Dummy classifier", DummyClassifier(strategy="prior"), {}),
        ("Logistic regression", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED), {"model__C":[.1, 1, 10]}),
        ("Random forest", RandomForestClassifier(n_estimators=180, class_weight="balanced_subsample", min_samples_leaf=10, random_state=SEED, n_jobs=2), {"model__max_depth":[4, 8]}),
        ("XGBoost", XGBClassifier(n_estimators=160, learning_rate=.08, random_state=SEED, n_jobs=2, eval_metric="logloss"), {"model__max_depth":[2, 3]})
    ]
    comparison, fitted = [], {}
    for name, estimator, grid in candidates:
        start = time.perf_counter()
        pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=folds, n_jobs=1, error_score="raise")
        search.fit(x, y)
        fitted[name] = search.best_estimator_
        comparison.append({"model":name, "cv_ap":float(search.best_score_), "cv_std":float(search.cv_results_["std_test_score"][search.best_index_]),
                           "params":search.best_params_, "fit_seconds":round(time.perf_counter()-start, 3)})
        print(name, comparison[-1], flush=True)
    champion = max(comparison, key=lambda row:row["cv_ap"])["model"]
    model = fitted[champion]
    oof = np.empty(len(y))
    for a,b in folds:
        fold_model = clone(model).fit(x.iloc[a], y.iloc[a])
        oof[b] = fold_model.predict_proba(x.iloc[b])[:,1]
    calibrator = LogisticRegression(C=1e4, solver="lbfgs").fit(sigmoid_inputs(oof), y)
    vp = calibrated(model, calibrator, vx)
    pp, rr, thresholds = precision_recall_curve(vy, vp)
    f1 = 2*pp[:-1]*rr[:-1]/np.maximum(pp[:-1]+rr[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    # No test results are calculated before selection, calibration and threshold are frozen.
    p = calibrated(model, calibrator, tx)
    result = metrics(ty, p, threshold)
    result["balanced_accuracy"] = (result["recall"] + result["tn"]/(result["tn"]+result["fp"]))/2
    result["raw_brier"] = float(np.mean((model.predict_proba(tx)[:,1] - ty)**2))
    result["constant_brier"] = float(np.mean((float(y.mean()) - ty)**2))
    for row in comparison:
        raw = fitted[row["model"]].predict_proba(tx)[:,1]
        row.update(test_ap=float(average_precision_score(ty,raw)), test_auc=float(roc_auc_score(ty,raw)))
    rule = tx["past_30plus"]
    rule_baseline = {"test_ap":float(average_precision_score(ty,rule)), "test_auc":float(roc_auc_score(ty,rule))}
    fpr,tpr,_ = roc_curve(ty,p)
    precision,recall,_ = precision_recall_curve(ty,p)
    from sklearn.calibration import calibration_curve
    observed,predicted = calibration_curve(ty,p,n_bins=8,strategy="quantile")
    from sklearn.inspection import permutation_importance
    importance = permutation_importance(model,tx,ty,scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=1)
    group_importance = sorted([{"feature":f,"mean":float(m),"std":float(s)} for f,m,s in zip(tx.columns,importance.importances_mean,importance.importances_std)],key=lambda a:a["mean"],reverse=True)
    bundle = {"model":model, "calibrator":calibrator, "threshold":threshold, "schema":{"statuses":STATUSES}}
    # Report actual inference timing across 30 synthetic calls.
    timings = [assess_history(["C","C","0","C","C","C"],bundle)["elapsed_ms"] for _ in range(30)]
    report = {"champion":champion,"threshold":threshold,"validation_f1":float(f1.max()),"test":result,
              "splits":{k:{"rows":len(v[1]),"positive":int(v[1].sum()),"profiles":v[2].group.nunique(),
                           "history_months":v[3][:6],"target_months":v[3][6:]} for k,v in parts.items()},
              "comparison":comparison,"rule":rule_baseline,"importance":group_importance,"fairness":audit_groups(tm,p,threshold),
              "curves":{"roc":sparse_curve(fpr,tpr),"pr":sparse_curve(recall,precision),"calibration":sparse_curve(predicted,observed)},
              "latency":{"calls":30,"median_ms":float(np.median(timings)),"p95_ms":float(np.percentile(timings,95))},
              "status_labels":dict(zip(STATUSES,STATUS_LABELS)),"seed":SEED}
    OUT.mkdir(exist_ok=True)
    save_bundle(bundle,OUT/"forecast_model.joblib")
    (OUT/"forecast_evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("INDEPENDENT TEST",champion,result,rule_baseline,flush=True)


if __name__ == "__main__":
    main()
