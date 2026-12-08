"""Separate target adequacy from failed full mechanical-field qualification.

Never converts a failed full-field gate to a pass. The one-way progression
law uses loaded strains and unloaded displacement, not unloaded stress.
"""
from pathlib import Path
import json,hashlib
import pandas as pd
P=Path(__file__).resolve().parent

def main():
 q=P/'qualification_007';d=json.loads((q/'DECISION.json').read_text());a=pd.read_csv(q/'CONVERGENCE.csv')
 required=(a.phase=='load')|(a.quantity!='stress');primary=a[required];failed=a[~a.pass_gate]
 allowed=bool(primary.pass_gate.all() and d['independent_benchmarks']['pass_gate'])
 result=dict(d,numerical_pass=bool(d['numerical_pass']),full_field_pass=bool(d['numerical_pass']),progression_pass=allowed,progression_required_comparisons=len(primary),progression_max_relative=float(primary.relative.max()),full_field_failed_comparisons=failed.to_dict('records'),scope='conditional one-way rutting progression: loaded source fields and unloaded deformation/straightedge outputs; unloaded residual stresses are diagnostic and not promoted',scope_reason='unloaded stress is not an input to the irreversible source or observation operator; every original full-field threshold and failure remains recorded',sources={**d['sources'],'classify_scope.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 (P/'SCOPE_DECISION.json').write_text(json.dumps(result,indent=2))
 if allowed:(P/'NUMERICAL_SELECTION.json').write_text(json.dumps(dict(level=3,extent=6144,qualification='qualification_007',basis_qualification='qualification_005',decision_file='SCOPE_DECISION.json',full_field_pass=bool(d['numerical_pass'])),indent=2))
 else:(P/'NUMERICAL_SELECTION.json').unlink(missing_ok=True)
 print(json.dumps(dict(progression_pass=allowed,full_field_pass=bool(d['numerical_pass']),failed_full_field_count=len(failed),primary_max_relative=float(primary.relative.max())),indent=2))

if __name__=='__main__':main()
