import unittest
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from creditrisk.data import load_data, FEATURES, SEED
from app import assess

ROOT=Path(__file__).resolve().parents[1]
class CreditRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,cls.audit=load_data(ROOT)
        cls.report=json.loads((ROOT/"artifacts/evaluation.json").read_text())
        cls.bundle=joblib.load(ROOT/"artifacts/model.joblib")
        cls.profile={k:v["example"] for k,v in cls.bundle["schema"].items()}
    def test_source_and_cohort(self):
        self.assertEqual(self.audit["application_rows"],438557)
        self.assertEqual(self.audit["credit_rows"],1048575)
        self.assertEqual(self.audit["initial_matched_ids"],36457)
        self.assertEqual(self.audit,self.report["dataset"])
        self.assertTrue(self.data.ID.is_unique)
        self.assertFalse(set(["ID","target","CODE_GENDER","DAYS_BIRTH","AGE_BAND","MONTHS_BALANCE","STATUS"]) & set(FEATURES))
        self.assertEqual(set(self.data.target.unique()),{0,1})
    def test_group_split(self):
        x,y,g=self.data[FEATURES],self.data.target,self.data.group
        rest,test=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(x,y,g))
        t,v=next(StratifiedGroupKFold(4,shuffle=True,random_state=SEED+1).split(x.iloc[rest],y.iloc[rest],g.iloc[rest]))
        sets=[set(g.iloc[i]) for i in [rest[t],rest[v],test]]
        self.assertFalse(any(a&b for i,a in enumerate(sets) for b in sets[i+1:]))
        for name,ix in zip(["train","validation","test"],[rest[t],rest[v],test]):
            self.assertEqual(len(ix),self.report["splits"][name]["rows"])
            self.assertEqual(int(y.iloc[ix].sum()),self.report["splits"][name]["positive"])
    def test_report_consistency(self):
        t=self.report["test"]
        self.assertEqual(sum(t[k] for k in ["tp","tn","fp","fn"]),self.report["splits"]["test"]["rows"])
        self.assertAlmostEqual(t["recall"],t["tp"]/(t["tp"]+t["fn"]))
        self.assertAlmostEqual(t["precision"],t["tp"]/(t["tp"]+t["fp"]))
        self.assertAlmostEqual(t["f1"],2*t["precision"]*t["recall"]/(t["precision"]+t["recall"]))
        self.assertEqual(self.report["champion"],max(self.report["comparison"],key=lambda m:m["cv_ap"])["model"])
        self.assertEqual(sum(r["n"] for r in self.report["fairness"] if r["field"]=="CODE_GENDER"),self.report["splits"]["test"]["rows"])
    def test_prediction_valid_and_repeatable(self):
        a=assess(self.profile,self.bundle); b=assess(self.profile,self.bundle)
        self.assertTrue(0<=a["score"]<=1)
        self.assertAlmostEqual(a["score"],b["score"])
        self.assertEqual(a["flagged"],a["score"]>=a["threshold"])
        self.assertEqual({d["feature"] for d in a["drivers"]},set(FEATURES))
        self.assertTrue(all(np.isfinite(d["delta"]) for d in a["drivers"]))
    def test_bad_profiles_rejected(self):
        for bad in [{},dict(self.profile,CODE_GENDER="F"),dict(self.profile,AMT_INCOME_TOTAL=-1),dict(self.profile,OCCUPATION_TYPE="nonexistent"),dict(self.profile,AMT_INCOME_TOTAL=float("nan"))]:
            with self.assertRaises(ValueError):assess(bad,self.bundle)

if __name__=="__main__": unittest.main()
