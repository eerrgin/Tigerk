"""CSV benchmark adapter for Tigerk's real Ag network.

Features and target scaling are fitted on training rows only. Reported predictions
and regression metrics are restored to the original target units.
"""
from __future__ import annotations
import argparse, contextlib, csv, io, json, math, random, sys
from pathlib import Path

def finite(value,label):
    number=float(value)
    if not math.isfinite(number): raise ValueError(label+" must be finite")
    return number

def metrics(actual,predicted):
    errors=[p-a for a,p in zip(actual,predicted)]
    mean=sum(actual)/len(actual); total=sum((v-mean)**2 for v in actual); residual=sum(e*e for e in errors)
    return {"n":len(actual),"mae":sum(abs(e) for e in errors)/len(errors),
            "rmse":math.sqrt(sum(e*e for e in errors)/len(errors)),
            "bias":sum(errors)/len(errors),"r2":None if total==0 else 1-residual/total}

def scale_features(train,other):
    width=len(train[0][0])
    low=[min(row[0][i] for row in train) for i in range(width)]
    high=[max(row[0][i] for row in train) for i in range(width)]
    def apply(features):
        return [0.0 if high[i]==low[i] else (features[i]-low[i])/(high[i]-low[i]) for i in range(width)]
    return [(apply(x),y,m) for x,y,m in train],[(apply(x),y,m) for x,y,m in other]

def load(path,target):
    with open(path,newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        if not reader.fieldnames or target not in reader.fieldnames: raise ValueError("CSV target column missing")
        features=[name for name in reader.fieldnames if name not in {target,"split","sample_id","provenance","dataset","seed","fold","group"}]
        if not features: raise ValueError("At least one numeric feature is required")
        records=[]
        for index,row in enumerate(reader,start=2):
            x=[finite(row[name],f"line {index} {name}") for name in features]
            y=finite(row[target],f"line {index} {target}")
            split=row.get("split","").strip().lower()
            if split and split not in {"train","validation","test"}: raise ValueError(f"line {index}: invalid split")
            records.append((x,y,{"sample_id":row.get("sample_id") or str(index-1),"split":split}))
    if len(records)<10: raise ValueError("At least 10 rows are required")
    return features,records

def run(tigerk_dir,csv_path,target,seed=11,epochs=300,test_fraction=.2,learning_rate=.3,provenance="measured"):
    if provenance not in {"measured","synthetic"}: raise ValueError("provenance must be measured or synthetic")
    sys.path.insert(0,str(Path(tigerk_dir).resolve()))
    from ag import Ag
    features,records=load(csv_path,target)
    explicit=any(meta["split"] for _,_,meta in records)
    if explicit:
        train=[r for r in records if r[2]["split"]=="train"]
        test=[r for r in records if r[2]["split"]=="test"]
        if not train or not test: raise ValueError("Explicit split requires train and test rows")
    else:
        shuffled=records[:]; random.Random(seed).shuffle(shuffled)
        cut=max(1,min(len(shuffled)-1,int(len(shuffled)*(1-test_fraction))))
        train,test=shuffled[:cut],shuffled[cut:]
    target_min=min(y for _,y,_ in train); target_max=max(y for _,y,_ in train)
    target_span=target_max-target_min
    train=[(x,0.5 if target_span==0 else (y-target_min)/target_span,meta) for x,y,meta in train]
    train,test=scale_features(train,test)
    network=Ag(len(features),[8,4,1],tohum=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        network.egit([([*x],[y]) for x,y,_ in train],tur_sayisi=epochs,oran=learning_rate,rapor=0)
    actual=[y for _,y,_ in test]
    predicted=[target_min+network.tahmin(x)[0]*target_span for x,_,_ in test]
    predictions=[{"sample_id":meta["sample_id"],"actual":y,"predicted":p,"seed":seed,
                  "split":"test","provenance":provenance} for (_,y,meta),p in zip(test,predicted)]
    return {"project":"Tigerk","engine":"Ag","features":features,"target":target,"seed":seed,
            "epochs":epochs,"train_n":len(train),"test_n":len(test),"metrics":metrics(actual,predicted),
            "predictions":predictions,"preprocessing":"feature and target scaling fitted on train rows only",
            "target_scaling":{"min":target_min,"max":target_max,"constant_target":target_span==0,"reported_units":"original target units"},
            "split_method":"explicit CSV split" if explicit else "seeded holdout",
            "provenance":provenance,"dataset":Path(csv_path).name}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tigerk-dir",required=True); parser.add_argument("--csv",required=True)
    parser.add_argument("--target",required=True); parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--epochs",type=int,default=300); parser.add_argument("--test-fraction",type=float,default=.2)
    parser.add_argument("--learning-rate",type=float,default=.3); parser.add_argument("--output",default="tigerk-validation.json")
    parser.add_argument("--csv-output",default="tigerk-validation.csv")
    parser.add_argument("--provenance",choices=["measured","synthetic"],required=True)
    args=parser.parse_args()
    if args.epochs<1 or not 0<args.test_fraction<1 or args.learning_rate<=0: parser.error("invalid training parameters")
    result=run(args.tigerk_dir,args.csv,args.target,args.seed,args.epochs,args.test_fraction,args.learning_rate,args.provenance)
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    with open(args.csv_output,"w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=["dataset","seed","split","sample_id","actual","predicted","provenance"])
        writer.writeheader()
        for row in result["predictions"]: writer.writerow({"dataset":result["dataset"],**row})
    print(json.dumps({k:v for k,v in result.items() if k!="predictions"},indent=2,allow_nan=False))
if __name__=="__main__": main()
