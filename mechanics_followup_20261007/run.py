"""Reproduce the corrected bounded screen into a NEW output directory."""
import argparse, json
from pathlib import Path
from . import mechanics as m
from . import measurement

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve prior outputs; select a new successor output directory')
    args.output.mkdir(parents=True);m.OUT=args.output;measurement.OUT=args.output
    measurement.run();m.derivative_checks();results=[]
    results.append(m.manufactured('displacement_strong_lbfgs'))
    ref=m.reference(m.config(1),1)
    # The independent analytical energy benchmark is useful even with reference blocked.
    results.append(m.manufactured_energy())
    if results[0]['pass_gate'] and ref[0]['pass_gate']:
        results.append(m.elastic('displacement_strong_lbfgs',1,ref))
    if results[-1]['pass_gate']:
        # Independent equilibrium and force assessment is permitted; field gates remain null.
        results.append(m.elastic('displacement_energy_shared_trace',1,ref))
    (args.output/'experiment_results.json').write_text(json.dumps(results,indent=2))
    # Current screen has no eligible candidate. No higher contrast or seeds are run.
    (args.output/'advancement.json').write_text(json.dumps(dict(eligible_for_escalation=any(r.get('case')=='ratio_1' and r['pass_gate'] for r in results),status='stop at bounded equal-material screen; inspect evidence before any new stage'),indent=2))

if __name__=='__main__':main()
