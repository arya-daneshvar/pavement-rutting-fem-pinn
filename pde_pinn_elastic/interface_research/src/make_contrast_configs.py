from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


ROOT=Path(__file__).resolve().parents[1]


def base():
    return {
        "experiment":{"name":"global_contrast","seed":6103},
        "geometry":{"width_m":4.0,"depth_m":1.5,"interface_depth_m":0.25},
        "materials":[{"name":"upper","E_mpa":100.0,"nu":0.35},{"name":"lower","E_mpa":100.0,"nu":0.35}],
        "loading":{"center_m":0.0,"contact_half_width_m":0.20,"peak_pressure_kpa":700.0},
        "scales":{"length_m":1.5,"stress_kpa":700.0,"modulus_mpa":500.0},
        "model":{"architecture":"global","formulation":"displacement","hidden_layers":4,"neurons":48,"hard_boundaries":True,"shared_trace":False},
        "interface":{"strategy":"fixed_penalty","evaluation":"exact","epsilon_m":0.0005,"pde_margin_m":0.0005},
        "collocation":{"train":{"interior_per_layer":96,"surface":96,"boundary":64,"interface":128,"force":513},"validation":{"interior_per_layer":384,"surface":256,"boundary":128,"interface":513,"force":2049}},
        "training":{"resample_every":20,"log_every":50,"patience":30,"gradient_clip":100.0,"stages":[
            {"name":"A_displacement","epochs":30,"learning_rate":0.001,"weights":{"upper_pde":0,"lower_pde":0,"surface":0,"displacement_boundary":20,"side_boundary":20,"outer_boundary":0,"interface_u":100,"interface_t":0,"force":0,"upper_constitutive":0,"lower_constitutive":0}},
            {"name":"B_layer_pde","epochs":250,"learning_rate":0.001,"weights":{"upper_pde":50,"lower_pde":50,"surface":0,"displacement_boundary":20,"side_boundary":20,"outer_boundary":0,"interface_u":100,"interface_t":0,"force":0,"upper_constitutive":0,"lower_constitutive":0}},
            {"name":"C_surface","epochs":400,"learning_rate":0.0007,"weights":{"upper_pde":50,"lower_pde":50,"surface":200,"displacement_boundary":20,"side_boundary":20,"outer_boundary":0,"interface_u":100,"interface_t":0,"force":0,"upper_constitutive":0,"lower_constitutive":0}},
            {"name":"D_interface","epochs":600,"learning_rate":0.0005,"weights":{"upper_pde":50,"lower_pde":50,"surface":200,"displacement_boundary":20,"side_boundary":20,"outer_boundary":0,"interface_u":100,"interface_t":200,"force":200,"upper_constitutive":0,"lower_constitutive":0}},
        ]},
        "augmented_lagrangian":{"initial_rho":50.0,"maximum_rho":2000.0,"growth":1.5,"update_frequency":50,"improvement_required":0.9},
        "benchmark":{"nx":100,"elements_per_layer":[10,30],"grid_nx":81,"grid_nz_per_layer":[21,41],"contact_edge_exclusion_m":0.05,"interface_exclusion_m":0.01,"corner_exclusion_m":0.04},
    }


def main():
    directory=ROOT/"configs"/"contrast"; directory.mkdir(parents=True,exist_ok=True)
    for ratio in (1,2,5,10,20,50):
        config=deepcopy(base()); config["experiment"]["name"]=f"global_contrast_ratio_{ratio}_continuation"; config["materials"][0]["E_mpa"]=100.0*ratio
        (directory/f"ratio_{ratio}.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    direct=deepcopy(base()); direct["experiment"]["name"]="global_contrast_ratio_50_direct"; direct["materials"][0]["E_mpa"]=5000.0
    (directory/"ratio_50_direct.yaml").write_text(yaml.safe_dump(direct,sort_keys=False),encoding="utf-8")


if __name__=="__main__": main()
