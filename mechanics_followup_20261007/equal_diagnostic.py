"""Independent strong/force audit despite blocked reference field certification.

No escalation beyond equal material; field comparisons explicitly provisional.
"""
import json
import numpy as np
import torch, yaml
from .mechanics import OUT,elastic,evaluate,TwoLayerPINN

def run():
    path=OUT/'reference_ratio_1'
    p=np.load(path/'frozen_points.npz'); f=dict(np.load(path/'fields.npz'))
    ref=json.loads((OUT/'reference_status.json').read_text())
    saved=OUT/'displacement_energy_shared_trace_ratio_1'
    if (saved/'model.pt').exists():
        c=yaml.safe_load((saved/'config.yaml').read_text()); model=TwoLayerPINN(c)
        model.load_state_dict(torch.load(saved/'model.pt',weights_only=True))
        met=evaluate(model,c,p['points_m'],p['tags'],f,saved)
        met['gates']['reference_convergence']=ref['pass_gate']
        met['reference_field_comparison_status']='provisional only; do not judge neural field accuracy against unconverged reference'
        met['gates']['displacement']=None;met['gates']['stress']=None;met['pass_gate']=False
        r=dict(candidate='displacement_energy_shared_trace',case='ratio_1',**met,**json.loads((saved/'runtime.json').read_text()))
        (saved/'metrics.json').write_text(json.dumps(r,indent=2))
    else:r=elastic('displacement_energy_shared_trace',1,(ref,p['points_m'],p['tags'],f))
    results=json.loads((OUT/'experiment_results.json').read_text()); results.append(r)
    (OUT/'experiment_results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':run()
