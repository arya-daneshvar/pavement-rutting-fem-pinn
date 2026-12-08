"""One bounded successor. Original validation is now development; new duration histories held out."""
from pathlib import Path
import json,hashlib,zipfile,xml.etree.ElementTree as E,time
import pandas as pd,numpy as np
from scipy.optimize import least_squares
from .monitor import Storage
P=Path(__file__).parent;O=P/'outputs'
def run():
 start=time.time();pr=json.loads((P/'SUCCESSOR_PROTOCOL.json').read_text());ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
 with Storage('bounded_successor_duration_holdout'):
  root=E.fromstring(zipfile.ZipFile(P/'sources/appendix a.docx').read('word/document.xml'));arr=[]
  for row in root.findall('.//w:tbl/w:tr',ns)[1:]:
   try:arr.append([float(''.join(c.itertext()).replace(' ','')) for c in row.findall('w:tc',ns)])
   except ValueError:continue
  d=pd.DataFrame(arr,columns=['N','Ep','T','S','P','C','D','A','M','F','B','E']);x=d[d['T']==20];x=x[(x.P==44)&(x.C==4)];cal=x[x.D==.1];val=x[x.D==.4];assert len(cal)==45 and len(val)==45
  def predict(df,z):return np.exp(z[0]+z[1]*np.log(df.S/10)+(z[2]+z[3]*np.log(df.S/10))*np.log(df.N*df.D/.1))
  def residual(z):
   if time.time()-start>30:raise TimeoutError('frozen30s calibration budget')
   return np.log(predict(cal,z))-np.log(cal.Ep)
  fit=least_squares(residual,[np.log(25),2,.1,.1],bounds=([np.log(.001),0,.001,0],[np.log(10000),10,.5,.4]),max_nfev=100);scale=float(cal.Ep.max()-cal.Ep.min());f=dict(protocol_sha256=hashlib.sha256((P/'SUCCESSOR_PROTOCOL.json').read_bytes()).hexdigest(),theta=fit.x.tolist(),A_microstrain=float(np.exp(fit.x[0])),m=float(fit.x[1]),b0=float(fit.x[2]),b1=float(fit.x[3]),calibration_n=len(cal),calibration_NRMSE=float(np.sqrt(np.mean((predict(cal,fit.x)-cal.Ep)**2))/scale),validation_labels_used=False,original_30psi_holdout_now_development=True,nfev=fit.nfev)
  path=O/'successor_calibration_frozen.json'
  if path.exists():assert json.loads(path.read_text())==f
  else:path.write_text(json.dumps(f,indent=2))
  val=val.copy();val['prediction_microstrain']=predict(val,fit.x);rows=[]
  for s,g in val.groupby('S'):
   err=g.prediction_microstrain-g.Ep;rows.append(dict(stress_psi=float(s),n=len(g),NRMSE=float(np.sqrt(np.mean(err**2))/scale),terminal_relative_error=float(abs(err.iloc[-1])/abs(g.Ep.iloc[-1]))))
  result=dict(calibration=f,independent_duration_histories=rows,pass_gate=all(r['NRMSE']<=.2 and r['terminal_relative_error']<=.2 for r in rows),rest_duration_s=.6,spatial_gate=False,spatial_reason='finite-rest scalar endpoint does not identify zero-total-load recovery curve or tensor flow; additionally requires independent history accuracy')
  val.to_csv(O/'successor_independent_duration_histories.csv',index=False);(O/'successor_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,help='New isolated replay directory; preserve sealed original outputs')
 args=parser.parse_args();O=Path(args.output);O.mkdir(parents=True,exist_ok=False);run()
