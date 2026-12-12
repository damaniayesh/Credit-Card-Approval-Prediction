import json
import unittest
from pathlib import Path
import joblib
import numpy as np
from creditrisk.forecast import prepare, history_features, assess_history, STATUSES
from creditrisk.train import calibrated

ROOT = Path(__file__).resolve().parents[1]

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT/"artifacts/forecast_evaluation.json").read_text())
        cls.bundle = joblib.load(ROOT/"artifacts/forecast_model.joblib")
        cls.parts = prepare(ROOT)

    def test_chronological_group_separation(self):
        train, val, test = [self.parts[k] for k in ("train","validation","test")]
        self.assertLess(train[3][-1], test[3][6])
        self.assertEqual(train[3][:6], list(range(-18,-12)))
        self.assertEqual(test[3][6:], list(range(-6,0)))
        groups = [set(part[2].group) for part in (train,val,test)]
        self.assertFalse(any(a & b for i,a in enumerate(groups) for b in groups[i+1:]))
        for name,(x,y,meta,months) in self.parts.items():
            self.assertEqual(len(x),self.report["splits"][name]["rows"])
            self.assertEqual(int(y.sum()),self.report["splits"][name]["positive"])

    def test_history_only_features(self):
        x = history_features([["C","0","X","1","2","C"]])
        self.assertEqual(x["past_30plus"].iloc[0],2)
        self.assertEqual(x["past_60plus"].iloc[0],1)
        self.assertEqual(x["max_severity"].iloc[0],2)
        self.assertEqual(x["count_C"].iloc[0],2)
        self.assertEqual(x["status_5"].iloc[0],-1)
        self.assertNotIn("ID",x.columns)

    def test_independent_report(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        x,y,_,_ = self.parts["test"]
        p = calibrated(self.bundle["model"],self.bundle["calibrator"],x)
        self.assertAlmostEqual(average_precision_score(y,p),self.report["test"]["average_precision"],places=7)
        self.assertAlmostEqual(roc_auc_score(y,p),self.report["test"]["roc_auc"],places=7)
        self.assertEqual(int(np.sum((p>=self.bundle["threshold"]) & (y==1))),self.report["test"]["tp"])
        self.assertEqual(self.report["champion"],max(self.report["comparison"],key=lambda m:m["cv_ap"])["model"])

    def test_synthetic_inference(self):
        history = ["C","C","0","C","C","C"]
        a,b = assess_history(history,self.bundle),assess_history(history,self.bundle)
        self.assertAlmostEqual(a["score"],b["score"])
        self.assertTrue(0<=a["score"]<=1)
        self.assertEqual(a["flagged"],a["score"]>=a["threshold"])

    def test_bad_histories(self):
        for invalid in [[],["X"]*6,["Z"]*6,["C"]*5,None,["C"]*5+[2]]:
            with self.assertRaises(ValueError):
                assess_history(invalid,self.bundle)

if __name__=="__main__":
    unittest.main()
