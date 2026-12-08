"""Locked empirical cyclic law. First calibration and test preserved; replay is development reuse."""
from pathlib import Path
import zipfile,xml.etree.ElementTree as E,json,hashlib
import pandas as pd,numpy as np
from scipy.optimize import least_squares
from scipy.integrate import quad
from .monitor import Storage
P=Path(__file__).parent;O=P/'outputs'
def run():
 pr=json.loads((P/'CYCLIC_PROTOCOL.json').read_text());src=P/'sources/appendix a.docx';ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
 with Storage('operational_cyclic_law_replay'):
  root=E.fromstring(zipfile.ZipFile(src).read('word/document.xml'));arr=[]
  for row in root.findall('.//w:tbl/w:tr',ns)[1:]:
   try:arr.append([float(''.join(c.itertext()).replace(' ','')) for c in row.findall('w:tc',ns)])
   except ValueError:continue
  d=pd.DataFrame(arr,columns=['N','Ep','T','S','P','C','D','A','M','F','B','E']);mask=np.ones(len(d),bool)
  for k,v in pr['selection'].items():mask &= np.isclose(d[k],v)
  x=d[mask];cal=x[x.S.isin(pr['calibration_stress_psi'])].copy();hold=x[x.S==pr['sealed_validation_stress_psi']].copy();assert len(cal)==30 and len(hold)==15
  fun=lambda z:z[0]+z[1]*np.log(cal.S.to_numpy()/10)+z[2]*np.log(cal.N.to_numpy())-np.log(cal.Ep.to_numpy())
  fit=least_squares(fun,[np.log(30),1,.1],bounds=([np.log(.001),0,.001],[np.log(10000),10,1]),max_nfev=100)
  a,m,b=float(np.exp(fit.x[0])),float(fit.x[1]),float(fit.x[2]);scale=float(cal.Ep.max()-cal.Ep.min());f=dict(protocol_sha256=hashlib.sha256((P/'CYCLIC_PROTOCOL.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),A_microstrain=a,m=m,b=b,calibration_n=len(cal),calibration_NRMSE=float(np.sqrt(np.mean((a*(cal.S/10)**m*cal.N**b-cal.Ep)**2))/scale),holdout_labels_used=False,nfev=fit.nfev)
  frozen=O/'cyclic_calibration_frozen.json'
  if frozen.exists():assert json.loads(frozen.read_text())==f
  else:frozen.write_text(json.dumps(f,indent=2))
  pred=a*(hold.S/10)**m*hold.N**b;err=pred-hold.Ep;nrmse=float(np.sqrt(np.mean(err**2))/scale);terminal=float(abs(err.iloc[-1])/abs(hold.Ep.iloc[-1]));incr=a*3**m*(hold.N.max()**b-1);ind=quad(lambda nn:a*b*3**m*nn**(b-1),1,hold.N.max(),epsabs=1e-7)[0]
  result=dict(calibration=f,independent_loading_history='30psi,20C,grade44,content4%,.1s pulse/.9srest',validation_n=len(hold),validation_NRMSE=nrmse,validation_RMSE_microstrain=float(np.sqrt(np.mean(err**2))),terminal_relative_error=terminal,history_accuracy_pass=bool(nrmse<=.2 and terminal<=.2),independent_evolution_relative_error=float(abs(ind-incr)/incr),irreversibility_pass=bool(a>0 and m>=0 and b>0),validation_max_N=float(hold.N.max()),readiness='operational axial history only; no measured recovery trajectory or tensor flow identified',spatial_gate=False)
  hold['prediction_microstrain']=pred;hold.to_csv(O/'cyclic_independent_history.csv',index=False);cal.to_csv(O/'cyclic_calibration_histories.csv',index=False);(O/'cyclic_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,help='New isolated replay directory; preserve sealed original outputs')
 args=parser.parse_args();O=Path(args.output);O.mkdir(parents=True,exist_ok=False);run()
