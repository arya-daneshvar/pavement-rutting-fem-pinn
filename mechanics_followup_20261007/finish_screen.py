"""Complete actual energy candidate and independent reference audit.

The duplicated common strong-form prerequisite is preserved as a failed result,
not counted as an energy run or used to combine metrics.
"""
import json
from .mechanics import OUT, config, reference, manufactured_energy, elastic

def run():
    results=json.loads((OUT/'experiment_results.json').read_text())
    # Independent reference verification is useful even when neural prerequisites fail.
    ref=reference(config(1),1)
    (OUT/'reference_status.json').write_text(json.dumps(ref[0],indent=2))
    m=manufactured_energy();results.append(m)
    (OUT/'experiment_results.json').write_text(json.dumps(results,indent=2))
    if m['pass_gate'] and ref[0]['pass_gate']:
        for ratio in (1,2,50):
            bundle=ref if ratio==1 else reference(config(ratio),ratio)
            if not bundle[0]['pass_gate']: break
            r=elastic('displacement_energy_shared_trace',ratio,bundle); results.append(r)
            (OUT/'experiment_results.json').write_text(json.dumps(results,indent=2))
            if not r['pass_gate']: break
    print('completed bounded follow-up',flush=True)

if __name__=='__main__':run()
