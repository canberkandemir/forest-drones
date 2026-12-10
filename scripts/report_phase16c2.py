"""Reproduce the AIResQ aggregate report from locked local prediction journals."""
import csv
import io
import json
import os
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from forestpersons.detection import greedy_match, box_iou, xywh_to_xyxy
from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction, evaluate_pycocotools
from forestpersons.statistical_validation import match_ranked_outcomes, froc_curve, sha256_file
from scripts.run_phase16c2_model import ROOT, SYSTEMS, ARCHIVE_HASH


def main():
    out = Path(os.environ["LOGXY_ARTIFACT_ROOT"])/"outputs/phase16c2_airesq"
    targets = json.loads((out/"targets.json").read_text())
    imgs = {i["id"]:i for i in targets["images"]}
    gt = defaultdict(list)
    sizes = []
    for a in targets["annotations"]:
        i=a["image_id"]
        gt[i].append(EvaluationGroundTruth(i,a["id"],xywh_to_xyxy(a["bbox"])))
        w,h=a["bbox"][2:]
        sizes.append([w,h,w/imgs[i]["width"],h/imgs[i]["height"]])
    allgt=[g for i in imgs for g in gt[i]]
    cfg=json.loads((ROOT/"configs/checkpoints.json").read_text())["checkpoints"]
    colors={"yolo":"teal","frozen":"royalblue","lora":"mediumpurple"}
    rows=[]; budgets=[]; source=[]; gallery={}; selected={}; size_rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for model,color in colors.items():
        db=sqlite3.connect(f"file:{out/model}.sqlite?mode=ro",uri=True)
        stamp=json.loads(db.execute("select config from metadata").fetchone()[0])
        ref=next(r for r in cfg if r["id"]==SYSTEMS[model][0])
        assert stamp["archive_sha256"]==ARCHIVE_HASH and stamp["targets_sha256"]==sha256_file(out/"targets.json")
        assert stamp["checkpoint_sha256"]==ref["sha256"] and stamp["source_threshold"]==ref["threshold"]
        pr={i:[EvaluationPrediction(i,v["box"],v["confidence"]) for v in json.loads(s)] for i,s in db.execute("select id,boxes from predictions")}
        assert pr.keys()==imgs.keys()
        allpred=[p for i in imgs for p in pr[i]]
        coco=evaluate_pycocotools(allgt,allpred,list(imgs))
        counts=Counter(); bins=defaultdict(Counter); gallery[model]={}; selected[model]={}
        for i in imgs:
            locked=[vars(p) for p in pr[i] if p.confidence>=ref["threshold"]]
            _,gm,pm=greedy_match([vars(g) for g in gt[i]],locked,.5)
            flags=set()
            counts["tp"]+=len(gm);counts["fp"]+=len(locked)-len(pm)
            for j,g in enumerate(gt[i]):
                best=max((box_iou(g.box,p.box) for p in pr[i]),default=0)
                counts["covered50"]+=best>=.5; counts["covered75"]+=best>=.75
                side=max(g.box[2]-g.box[0],g.box[3]-g.box[1])
                b="<16" if side<16 else "16-32" if side<32 else ">=32"
                bins[b]["gt"]+=1; bins[b]["tp"]+=j in gm
                if side<16: flags.add("tiny")
                flags.add("correct" if j in gm else "miss")
            for j,p in enumerate(locked):
                if j in pm: continue
                best=max((box_iou(g.box,p["box"]) for g in gt[i]),default=0)
                kind="duplicate" if best>=.5 else "localization" if best>=.1 else "background"
                counts[kind]+=1;flags.add(kind)
            gallery[model][i]=(flags,gm)
            selected[model][i]=locked
        tp,fp=counts["tp"],counts["fp"]; ng=len(allgt)
        row=dict(model=model,**{k:coco[k] for k in ("AP","AP50","AP75","AR@100","AP_small","AP_medium","AP_large")},
                 recall=tp/ng,precision=tp/(tp+fp),F1=2*tp/(ng+tp+fp),FP_per_image=fp/len(imgs),
                 FN=ng-tp,coverage50=counts["covered50"]/ng,coverage75=counts["covered75"]/ng,**counts)
        rows.append(row)
        for b,c in bins.items():size_rows.append(dict(model=model,size=b,**c,recall=c["tp"]/c["gt"]))
        for ax,iou in zip(axes,(.5,.75)):
            outcomes=match_ranked_outcomes(gt,pr,list(imgs),dict.fromkeys(imgs,0),iou,100)
            curve=froc_curve(outcomes,np.ones(1),np.array([len(imgs)]),np.array([ng]),{})
            x=np.array([p["fp_per_image"] for p in curve]);y=np.array([p["recall"] for p in curve])
            ax.step(x,y,where="post",label=model,color=color);ax.set(xlim=(0,.45),xlabel="FP/image",ylabel="Recall",title=f"IoU ≥ {iou}")
            for budget in (.15,.25,.35,.425):
                idx=np.searchsorted(x,budget,side="right")-1
                budgets.append(dict(model=model,iou=iou,budget=budget,recall=float(y[idx]) if budget<=max(x) else None,actual_fp=float(x[idx]) if budget<=max(x) else None))
        bench=ROOT/"docs/benchmarks/phase16a6_thermal_yolo_training_20261126.csv"
        for v in csv.DictReader(bench.open()):
            if v["dataset"]!="ForestPersonsIR" or v["model"]!={"yolo":"YOLO11s thermal","lora":"LoRA DINOv3 Full-MVR FCOS","frozen":"Frozen DINOv3 Full-MVR FCOS"}[model] or float(v["threshold"])!=ref["threshold"]: continue
            for k,src in (("AP","AP"),("AP50","AP50"),("AP75","AP75"),("AR@100","AR100"),("recall","recall"),("FP_per_image","fp_per_image")):
                val=float(v[src]); source.append(dict(model=model,split=v["split"],metric=k,source=val,target=row[k],delta=row[k]-val,ratio=row[k]/val))
    for ax in axes:ax.axvline(.425,ls="--",color="grey");ax.legend()
    fig.tight_layout();fig.savefig(out/"froc.png");plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,k in zip(axs.flat,("AP","AP75","recall","FP_per_image")):
        for j,r in enumerate(rows):
            vals=[next(v["source"] for v in source if v["model"]==r["model"] and v["split"]==s and v["metric"]==k) for s in ("val600","test1376")]
            ax.bar(np.arange(3)+j*.24,vals+[r[k]],width=.24,color=colors[r["model"]],label=r["model"])
        ax.set_xticks(np.arange(3)+.24,["IR val600","IR test1376","AIResQ"]);ax.set_title(k);ax.legend(fontsize=8)
        if k=="FP_per_image":ax.axhline(.425,color="grey",ls="--")
    fig.tight_layout();fig.savefig(out/"transfer.png");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4));arr=np.array(sizes)
    axs[0].hist(arr[:,:2],bins=35,label=["width","height"]);axs[0].legend();axs[0].set(xlabel="Native pixels",ylabel="People")
    for model in colors:
        vals={r["size"]:r["recall"] for r in size_rows if r["model"]==model}
        axs[1].plot(list(("<16","16-32",">=32")),[vals.get(k,np.nan) for k in ("<16","16-32",">=32")],marker="o",color=colors[model],label=model)
    axs[1].set(xlabel="Box maximum side (pixels)",ylabel="Locked recall");axs[1].legend()
    fig.tight_layout();fig.savefig(out/"size.png");plt.close(fig)
    examples={}
    for i in imgs:
        for label in ("correct","miss","tiny","localization","background"):
            if label in gallery["yolo"][i][0]:examples.setdefault(label,i)
        y=gallery["yolo"][i][1];d=gallery["frozen"][i][1]|gallery["lora"][i][1]
        if y-d:examples.setdefault("YOLO-only",i)
        if d-y:examples.setdefault("DINO-only",i)
    with ZipFile(Path(os.environ["LOGXY_DATA_ROOT"])/"airesq/AIResQ_Benchmark.zip") as z:
        canvas=Image.new("RGB",(960,len(examples)*280),"white");draw=ImageDraw.Draw(canvas)
        for n,(label,i) in enumerate(examples.items()):
            original=Image.open(io.BytesIO(z.read(imgs[i]["file_name"]))).convert("RGB")
            for j,model in enumerate(colors):
                panel=original.copy();p=ImageDraw.Draw(panel)
                for g in gt[i]:p.rectangle(g.box,outline="lime",width=3)
                for det in selected[model][i]:p.rectangle(det["box"],outline="magenta",width=3)
                canvas.paste(panel.resize((320,256)),(320*j,280*n+20));draw.text((320*j,280*n),f"{label} | {model} | image {i}",fill="black")
        canvas.save(out/"gallery.jpg")
    result=dict(metrics=rows,froc=budgets,source_comparison=source,size_recall=size_rows,
        size_percentiles={str(q):np.percentile(arr,q,axis=0).tolist() for q in (10,50,90)},examples=examples)
    (out/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
