from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml

from .collocation import generate
from .losses import compute, weighted_total
from .models import TwoLayerPINN


INTERFACE_KEYS=("interface_ux","interface_uz","interface_szz","interface_txz")


@dataclass
class AugmentedLagrangian:
    multipliers: dict[str,float]
    rho: dict[str,float]
    maximum_rho: float
    growth: float
    previous_rmse: dict[str,float]

    @classmethod
    def create(cls, config):
        al=config["augmented_lagrangian"]
        return cls({key:0.0 for key in INTERFACE_KEYS},{key:float(al["initial_rho"]) for key in INTERFACE_KEYS},float(al["maximum_rho"]),float(al["growth"]),{key:float("inf") for key in INTERFACE_KEYS})

    def update(self,residuals:dict[str,torch.Tensor],improvement_required:float):
        for key,value in residuals.items():
            mean=float(torch.mean(value).detach()); rmse=float(torch.sqrt(torch.mean(value.square())).detach())
            self.multipliers[key]+=self.rho[key]*mean
            # Grow only when the pointwise RMS stagnates; both lambda and rho
            # are capped to prevent runaway AL oscillations.
            if rmse>improvement_required*self.previous_rmse[key]: self.rho[key]=min(self.maximum_rho,self.rho[key]*self.growth)
            self.multipliers[key]=float(np.clip(self.multipliers[key],-self.maximum_rho,self.maximum_rho))
            self.previous_rmse[key]=rmse


def load_config(path:Path)->dict:
    config=yaml.safe_load(path.read_text(encoding="utf-8")); config["_path"]=str(path.resolve()); return config


def config_hash(config):
    clean={key:value for key,value in config.items() if not key.startswith("_")}
    return hashlib.sha256(json.dumps(clean,sort_keys=True).encode()).hexdigest()


def gradient_norms(model,result,weights):
    mapping={"upper_pde":"upper_pde","lower_pde":"lower_pde","interface_displacement":"interface_u","interface_traction":"interface_t","force_balance":"force","upper_constitutive":"upper_constitutive","lower_constitutive":"lower_constitutive"}
    output={}
    parameters=[p for p in model.parameters() if p.requires_grad]
    for label,key in mapping.items():
        value=float(weights.get(key,0))*result.components[key]
        if not value.requires_grad:
            output[label]=0.0
            continue
        grads=torch.autograd.grad(value,parameters,retain_graph=True,allow_unused=True)
        output[label]=float(torch.sqrt(sum(torch.sum(g.square()) for g in grads if g is not None)).detach()) if any(g is not None for g in grads) else 0.0
    boundary_value=sum(float(weights.get(key,0))*result.components[key] for key in ("surface","displacement_boundary","side_boundary","outer_boundary"))
    if boundary_value.requires_grad:
        grads=torch.autograd.grad(boundary_value,parameters,retain_graph=True,allow_unused=True)
        output["outer_boundaries"]=float(torch.sqrt(sum(torch.sum(g.square()) for g in grads if g is not None)).detach())
    else: output["outer_boundaries"]=0.0
    return output


def train(config_path:Path,output:Path,*,seed_override=None,initial_checkpoint:Path|None=None):
    config=load_config(config_path)
    if seed_override is not None: config["experiment"]["seed"]=int(seed_override)
    seed=int(config["experiment"]["seed"]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dtype=torch.float64; device=torch.device("cpu"); torch.set_default_dtype(dtype)
    output.mkdir(parents=True,exist_ok=True); (output/"effective_config.yaml").write_text(yaml.safe_dump({k:v for k,v in config.items() if not k.startswith("_")},sort_keys=False),encoding="utf-8")
    model=TwoLayerPINN(config).to(dtype=dtype,device=device)
    transfer_source=None
    if initial_checkpoint is not None:
        saved=torch.load(initial_checkpoint,map_location=device,weights_only=False); model.transfer_compatible_state(saved["model_state"]); transfer_source=str(initial_checkpoint.resolve())
    validation=generate(config,seed+900001,validation=True); validation.save(output/"validation_points.npz",seed+900001)
    al_state=AugmentedLagrangian.create(config) if config["interface"]["strategy"]=="augmented_lagrangian" else None
    process=psutil.Process(os.getpid()); initial_rss=process.memory_info().rss; peak_rss=initial_rss; start=time.perf_counter(); history=[]; gradient_rows=[]; global_epoch=0
    resample_every=int(config["training"]["resample_every"]); log_every=int(config["training"]["log_every"]); al_frequency=int(config["augmented_lagrangian"]["update_frequency"])
    for stage_index,stage in enumerate(config["training"]["stages"]):
        weights={key:float(value) for key,value in stage["weights"].items()}; optimizer=torch.optim.Adam(model.parameters(),lr=float(stage["learning_rate"])); points=None
        best=float("inf"); best_state=None; patience=0
        for stage_epoch in range(1,int(stage["epochs"])+1):
            global_epoch+=1
            if points is None or (stage_epoch-1)%resample_every==0: points=generate(config,seed+stage_index*100000+stage_epoch)
            result=compute(model,points,config,dtype,device); total=weighted_total(result,weights,al_state)
            if not torch.isfinite(total): raise FloatingPointError("non-finite training loss")
            optimizer.zero_grad(set_to_none=True); total.backward(); gradient_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float(config["training"]["gradient_clip"])); optimizer.step(); peak_rss=max(peak_rss,process.memory_info().rss)
            if al_state is not None and stage_epoch%al_frequency==0 and (weights.get("interface_u",0)>0 or weights.get("interface_t",0)>0):
                al_state.update(result.interface_residuals,float(config["augmented_lagrangian"]["improvement_required"]))
            if stage_epoch==1 or stage_epoch%log_every==0 or stage_epoch==int(stage["epochs"]):
                validation_result=compute(model,validation,config,dtype,device); validation_total=weighted_total(validation_result,weights,al_state)
                row={"stage":stage["name"],"stage_epoch":stage_epoch,"global_epoch":global_epoch,"train_total":float(total.detach()),"validation_total":float(validation_total.detach()),"gradient_norm":float(gradient_norm),"wall_seconds":time.perf_counter()-start,"rss_mb":process.memory_info().rss/2**20}
                row.update({"train_"+key:float(value.detach()) for key,value in result.components.items()}); row.update({"validation_"+key:float(value.detach()) for key,value in validation_result.components.items()}); row.update({"validation_"+key:float(value.detach()) for key,value in validation_result.diagnostics.items()}); history.append(row)
                gradient_result=compute(model,points,config,dtype,device)
                norms=gradient_norms(model,gradient_result,weights); gradient_rows.append({"stage":stage["name"],"epoch":global_epoch,**norms})
                score=float(validation_total.detach())
                if score<best*(1-1e-5): best=score; best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}; patience=0
                else: patience+=1
                if patience>=int(config["training"]["patience"]): break
        if best_state is not None: model.load_state_dict(best_state)
    fieldnames=list(dict.fromkeys(key for row in history for key in row));
    with (output/"convergence.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=fieldnames); writer.writeheader(); writer.writerows(history)
    with (output/"gradient_diagnostics.csv").open("w",newline="",encoding="utf-8") as handle: writer=csv.DictWriter(handle,fieldnames=list(gradient_rows[0])); writer.writeheader(); writer.writerows(gradient_rows)
    checkpoint={"model_state":model.state_dict(),"config_hash":config_hash(config),"seed":seed,"global_epoch":global_epoch,"transfer_source":transfer_source,"al_state":None if al_state is None else {"multipliers":al_state.multipliers,"rho":al_state.rho}}
    torch.save(checkpoint,output/"best_model.pt")
    final=compute(model,validation,config,dtype,device)
    manifest={"name":config["experiment"]["name"],"seed":seed,"architecture":model.architecture,"formulation":model.formulation,"interface_strategy":config["interface"]["strategy"],"material_ratio":float(config["materials"][0]["E_mpa"])/float(config["materials"][1]["E_mpa"]),"uses_fem_fields_in_training":False,"transfer_source":transfer_source,"epochs_completed":global_epoch,"wall_seconds":time.perf_counter()-start,"peak_rss_delta_mb":(peak_rss-initial_rss)/2**20,"parameter_count":sum(p.numel() for p in model.parameters()),"final_validation_components":{key:float(value.detach()) for key,value in final.components.items()},"final_validation_diagnostics":{key:float(value.detach()) for key,value in final.diagnostics.items()}}
    (output/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return manifest


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); parser.add_argument("--seed",type=int); parser.add_argument("--initial-checkpoint",type=Path); args=parser.parse_args(); print(json.dumps(train(args.config,args.output,seed_override=args.seed,initial_checkpoint=args.initial_checkpoint),indent=2))


if __name__=="__main__": main()
