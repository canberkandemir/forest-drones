"""Offline patch-kNN proposalization pilot; no DINOv3 backbone inference."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from typing import Any
import numpy as np, torch
from forestpersons import ForestPersonsDataset
from forestpersons.detection import evaluate_image_matches, box_iou
from forestpersons.evaluation import EvaluationGroundTruth,EvaluationPrediction,evaluate_pycocotools
from forestpersons.dinov3_detector import annotations_to_ground_truth,cache_path_for_file,load_feature_cache
from forestpersons.patch_knn import cosine_knn_anomaly_scores
from forestpersons.patch_knn_proposals import patch_scores_to_proposals

def rows(p):
 d=json.loads(p.read_text()); return d["images"] if isinstance(d,dict) else d
def samples(root,split,manifest):
 ds=ForestPersonsDataset(root,split=split); by={s.file_name:s for s in ds.samples}; ss=[by[x["file_name"]] for x in rows(manifest)]
 if len({s.image_id for s in ss})!=len(ss): raise ValueError("duplicate image IDs")
 return ss
def pred_json(p):
 out={}
 for x in json.loads(p.read_text()):
  a,b,w,h=x["bbox"]; out.setdefault(int(x["image_id"]),[]).append({"box":[a,b,a+w,b+h],"confidence":float(x["score"])})
 return out
def nms(ps):
 out=[]
 for p in sorted(ps,key=lambda x:-float(x["confidence"])):
  if all(box_iou(p["box"],q["box"])<.5 for q in out): out.append(p)
 return out
def score(ss,cache,bank,device,out,batch):
 out.mkdir(parents=True,exist_ok=True); result={}; bank=bank.to(device)
 for s in ss:
  f=out/(s.file_name.replace("/","__")+".npz")
  if f.exists(): result[s.image_id]=np.load(f)["scores"]; continue
  feat,info=load_feature_cache(cache_path_for_file(cache,s.file_name))
  with torch.inference_mode(): z=cosine_knn_anomaly_scores(feat.to(device),bank,batch_size=batch).cpu().numpy().astype(np.float16)
  np.savez_compressed(f,scores=z); result[s.image_id]=z
 return result
def props(ss,cache,maps,t):
 return {s.image_id:patch_scores_to_proposals(maps[s.image_id],load_feature_cache(cache_path_for_file(cache,s.file_name))[1],t) for s in ss}
def stats(ss,preds):
 total={"tp":0,"fp":0,"fn":0}; vis={v:{"tp":0,"fn":0} for v in (20,40,70,100)}
 for s in ss:
  g=annotations_to_ground_truth(s.annotations); _,mg,mp,st,_=evaluate_image_matches(g,preds.get(s.image_id,[]),.5); total["tp"]+=len(mg); total["fp"]+=st["false_positives"]; total["fn"]+=len(g)-len(mg)
  for i,x in enumerate(g):
   v=int(x["visibility_level"])
   if v in vis: vis[v]["tp" if i in mg else "fn"]+=1
 total.update(recall=total["tp"]/max(1,total["tp"]+total["fn"]),precision=total["tp"]/max(1,total["tp"]+total["fp"]),fp_per_image=total["fp"]/max(1,len(ss)))
 for v,x in vis.items(): x["recall"]=x["tp"]/max(1,x["tp"]+x["fn"])
 return {"overall":total,"by_visibility":vis}
def choose(ss,maps,cache,thresholds):
 best=None
 for t in thresholds:
  st=stats(ss,props(ss,cache,maps,t)); r={"threshold":t,**st["overall"]}
  if r["fp_per_image"]<=.425 and (best is None or r["recall"]>best["recall"] or (r["recall"]==best["recall"] and t>best["threshold"])): best=r
 return best or {"threshold":max(thresholds),"recall":0.0,"fp_per_image":float("inf")}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--calibration-manifest",type=Path,required=True); p.add_argument("--holdout-manifest",type=Path,required=True); p.add_argument("--calibration-cache",type=Path,required=True); p.add_argument("--holdout-cache",type=Path,required=True); p.add_argument("--bank",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--detector-json",type=Path); p.add_argument("--device",default="cpu"); p.add_argument("--knn-batch-size",type=int,default=8192); a=p.parse_args()
 if (a.output_dir/"summary.json").exists(): raise SystemExit("refusing to overwrite completed output")
 a.output_dir.mkdir(parents=True,exist_ok=True); cal=samples(a.root,"val",a.calibration_manifest); hold=samples(a.root,"val",a.holdout_manifest); b=torch.load(a.bank,map_location="cpu",weights_only=False)["features"].float()
 cm=score(cal,a.calibration_cache,b,a.device,a.output_dir/"patch_scores_calibration",a.knn_batch_size); hm=score(hold,a.holdout_cache,b,a.device,a.output_dir/"patch_scores_holdout",a.knn_batch_size); ts=[round(float(x),3) for x in np.arange(.05,.501,.025)]; selected=choose(cal,cm,a.calibration_cache,ts); hp=props(hold,a.holdout_cache,hm,selected["threshold"]); result={"protocol":{"proposal":"8-connected high-score patch components; union patch cells mapped by cached scale; NMS=.50; threshold selected on calibration200","bank":str(a.bank),"calibration_images":len(cal),"holdout_images":len(hold),"device":a.device,"threshold_grid":ts},"selected":selected,"standalone_holdout":stats(hold,hp)}
 allgt=[]
 for s in hold:
  for g in annotations_to_ground_truth(s.annotations): allgt.append(EvaluationGroundTruth(s.image_id,g["annotation_id"],g["box"],g["visibility_level"],g["pose"]))
 pp=[EvaluationPrediction(s.image_id,x["box"],float(x["confidence"])) for s in hold for x in hp[s.image_id]]; result["coco_holdout"]=evaluate_pycocotools(allgt,pp,[s.image_id for s in hold])
 if a.detector_json:
  d=pred_json(a.detector_json); u={s.image_id:nms(d.get(s.image_id,[])+[dict(x,confidence=min(.49,float(x["confidence"])*.5)) for x in hp[s.image_id]]) for s in hold}; result["detector_holdout"]=stats(hold,d); result["union_holdout"]=stats(hold,u)
 (a.output_dir/"summary.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
