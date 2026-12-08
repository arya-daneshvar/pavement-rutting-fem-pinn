"""Read-only reproducibility verification from sealed fitted parameters."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from .material import predict
P=Path(__file__).parent;O=P/'outputs'
def run():
 manifest=json.loads((P/'MANIFEST.json').read_text())
 for name,value in manifest.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==value,name
 f=json.loads((O/'calibration_frozen.json').read_text());r=json.loads((O/'material_result.json').read_text());d=pd.read_csv(O/'independent_specimen_validation.csv');p,_=predict(d,np.array(f['theta']),.261);mask=d.independent_validation_row.to_numpy(bool);rmse=float(np.sqrt(np.mean((p[mask]-d.true_strain.to_numpy()[mask])**2)));assert abs(rmse-r['validation_RMSE_strain'])<1e-12;assert np.max(np.abs(p-d.prediction_true_strain))<1e-12
 c=json.loads((O/'cyclic_calibration_frozen.json').read_text());v=pd.read_csv(O/'cyclic_independent_history.csv');pp=c['A_microstrain']*(v.S/10)**c['m']*v.N**c['b'];assert np.max(abs(pp-v.prediction_microstrain))<1e-10;assert not json.loads((O/'cyclic_result.json').read_text())['history_accuracy_pass']
 s=json.loads((O/'successor_calibration_frozen.json').read_text());z=np.array(s['theta']);v=pd.read_csv(O/'successor_independent_duration_histories.csv');pp=np.exp(z[0]+z[1]*np.log(v.S/10)+(z[2]+z[3]*np.log(v.S/10))*np.log(v.N*v.D/.1));assert np.max(abs(pp-v.prediction_microstrain))<1e-9;assert not json.loads((O/'successor_result.json').read_text())['pass_gate']
 survey=json.loads((O/'survey_components.json').read_text());assert survey['registration_physically_certified']==0 and survey['same_date_distinct_repeat_rows']==0
 print(json.dumps(dict(status='PASS',verified_hashes=len(manifest),prediction_replay_max_error_strain=float(np.max(np.abs(p-d.prediction_true_strain))),preserved_failed_cyclic_gate=True,preserved_failed_duration_gate=True,spatial_training_performed=False,forecast_training_performed=False),indent=2))
if __name__=='__main__':run()
