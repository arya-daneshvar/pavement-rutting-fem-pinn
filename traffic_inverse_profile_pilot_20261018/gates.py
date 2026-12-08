"""Fail-closed prerequisites for empirical pilot stages. Does not fabricate skipped results."""
from runtime import *
def decisions():
 t=json.loads((O/'TRAFFIC_QUALIFICATION.json').read_text());p=json.loads((O/'PROFILE_PREPARATION.json').read_text());n=json.loads((O/'NUMERICAL_DECISION.json').read_text()) if (O/'NUMERICAL_DECISION.json').exists() else {}
 checks={'qualified_traffic_forcing':t['qualified_forcing_rows']>0 and t['qualified_forcing_rows']==t['rows'],'registered_physical_evolution':p['registration_qualified'],'full_numerical_qualification':n.get('all_required_gates_pass',False),'aggregation_qualified':False,'field_fit_frozen':False,'prediction_seal_exists':(O/'PREDICTION_SEAL.json').exists()}
 blockers=[k for k,v in checks.items() if not v]
 stages={'reference_library':{'status':'not_started','blockers':[k for k in ['qualified_traffic_forcing','registered_physical_evolution','full_numerical_qualification'] if not checks[k]]},'cycle_accumulation':{'status':'not_started','blockers':['reference_library_not_qualified']},'four_scalar_field_fits':{'status':'not_started','blockers':blockers[:4]},'heldout_evaluation':{'status':'sealed_not_opened','blockers':['field_fit_frozen','prediction_seal_exists']},'expansion':{'status':'not_authorized_by_pilot_result','blockers':['no_qualified_heldout_forecast']}}
 return checks,stages
if __name__=='__main__':
 checks,stages=decisions();save('DOWNSTREAM_STAGE_DECISIONS.json',{'checks':checks,'stages':stages,'fit_calls':0,'library_cases':0,'heldout_elevation_reads':0,'no_placeholder_predictions_or_scores':True});print(json.dumps(stages,indent=2))
