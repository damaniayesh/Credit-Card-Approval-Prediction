"""Local-only research dashboard: python app.py."""
import argparse
import json
import time
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
import pandas as pd
from creditrisk.train import calibrated
from creditrisk.data import FEATURES

ROOT=Path(__file__).resolve().parent
REPORT=ROOT/"artifacts/evaluation.json"
MODEL=ROOT/"artifacts/model.joblib"

def assess(profile, bundle):
    schema=bundle["schema"]
    if not isinstance(profile,dict) or set(profile)!=set(FEATURES):
        raise ValueError("Provide every model feature and no extra fields.")
    row={}
    for field,s in schema.items():
        v=profile[field]
        if s["type"]=="number":
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not s["min"]<=v<=s["max"]:
                raise ValueError(f"{field}: value must be between {s['min']} and {s['max']}.")
        elif v not in s["options"]:
            raise ValueError(f"{field}: select a known category.")
        row[field]=v
    start=time.perf_counter()
    model,cal=bundle["model"],bundle["calibrator"]
    variants=[row]+[{**row,f:schema[f]["example"]} for f in FEATURES]
    p=calibrated(model,cal,pd.DataFrame(variants,columns=FEATURES))
    drivers=sorted([{"feature":f,"delta":float(p[0]-p[i+1])} for i,f in enumerate(FEATURES)],
                   key=lambda d:abs(d["delta"]),reverse=True)
    return {"score":float(p[0]),"threshold":bundle["threshold"],"flagged":bool(p[0]>=bundle["threshold"]),
            "drivers":drivers,"elapsed_ms":round((time.perf_counter()-start)*1000,1)}

class Handler(BaseHTTPRequestHandler):
    def send(self,status,body,kind):
        self.send_response(status); self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store")
        self.end_headers(); self.wfile.write(body)
    def json(self,status,obj):
        self.send(status,json.dumps(obj,allow_nan=False).encode(),"application/json; charset=utf-8")
    def do_GET(self):
        paths={"/":("index.html","text/html; charset=utf-8"),"/style.css":("style.css","text/css; charset=utf-8"),"/app.js":("app.js","application/javascript; charset=utf-8")}
        if self.path=="/api/report": return self.json(200,self.server.report)
        if self.path not in paths: return self.json(404,{"error":"Not found"})
        file,kind=paths[self.path]
        self.send(200,(ROOT/"static"/file).read_bytes(),kind)
    def do_POST(self):
        if self.path!="/api/assess":return self.json(404,{"error":"Not found"})
        try:
            count=int(self.headers.get("Content-Length","0"))
            if not 0<count<=8192:raise ValueError("Invalid request size.")
            profile=json.loads(self.rfile.read(count))
            self.json(200,assess(profile,self.server.bundle))
        except (ValueError,TypeError,KeyError) as e:self.json(400,{"error":str(e)})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    if not REPORT.exists() or not MODEL.exists(): parser.error("Run python -m creditrisk.train first.")
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    server.report=json.loads(REPORT.read_text())
    server.bundle=joblib.load(MODEL)
    print(f"Research dashboard: http://127.0.0.1:{args.port}",flush=True)
    server.serve_forever()
if __name__=="__main__":main()
