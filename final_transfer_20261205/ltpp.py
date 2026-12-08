from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np
import pandas as pd
import torch,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
import matched
H=Path(__file__).resolve().parent
R=H.parent
sys.path.insert(0,str(R/'ltpp_fem_pinn_20261205'))
import train as old
sys.path.insert(0,str(R/'conditional_fem_pinn_20261103'))
from fem import solve
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=json.loads((H/'transfer.json').read_text())['p']
    data,paths,_=old.assemble(R)
    sources=json.loads((H/'legacy_replay/provenance.json').read_text())['sources']
    for path in paths:assert hashlib.sha256(path.read_bytes()).hexdigest()==sources[str(path.relative_to(R))]
    splits=pd.read_csv(R/'multisection_field_20261102/audit_001/SPLITS.csv')
    splits.SURVEY_DATE=pd.to_datetime(splits.SURVEY_DATE)
    chk=data.merge(splits,on=['section_id','physical_id','SURVEY_DATE'],validate='one_to_one')
    assert len(chk)==len(data) and chk.evaluation_role_x.equals(chk.evaluation_role_y)
    reference=solve(nx_lane=144,nz_layer=12,width=21.6,depth=12)['scalar'][:2]
    allpred=[]
    for mode in ['anchored','cold_start']:
        orig=old.cohort(data,mode)
        for setting in ['section','origin']:
            d=orig.copy()
            dest=H/setting/mode;dest.mkdir(parents=True,exist_ok=True)
            cols=old.FEATURES.copy()
            if setting=='origin':
                cols=cols[6:]
                d[old.FEM_FEATURES]=np.tile(reference,(len(d),1))
            if mode=='cold_start': cols=[c for c in cols if not c.startswith('anchor_')]
            a=d[['anchor_left','anchor_right']].to_numpy()
            b=d[old.FEM_FEATURES].to_numpy()
            n0=d.count_origin.to_numpy();n1=d.count_target.to_numpy()
            t=d.assumed_T_F.to_numpy()/100
            arrays=tuple(map(matched.tensor,(a,b,n0,n1,t)))
            weights=1/d.groupby(['evaluation_role','physical_id']).row_id.transform('size').to_numpy()
            basic=d[['row_id','section_id','physical_id','evaluation_role','Y_mm','origin_date','SURVEY_DATE','start']].assign(mode=mode,setting=setting,anchor=a.max(1))
            def add(name,pred):
                allpred.append(basic.assign(model=name,prediction_mm=pred))
            if setting=='section':
                prev=pd.read_csv(H/'legacy_replay'/mode/'predictions.csv')
                for name,g in prev.groupby('model'):
                    add(name,g.set_index('row_id').loc[d.row_id,'prediction_mm'].to_numpy())
            else:
                if mode=='anchored':add('Persistence',a.max(1))
                add('Fixed-law FEM',(a+b*(n1**.4791-n0**.4791)[:,None]*t[:,None]**1.5606).max(1))
                mask=d.evaluation_role.eq('training')
                tree=HistGradientBoostingRegressor(max_iter=170,max_leaf_nodes=7,l2_regularization=8,learning_rate=.045,min_samples_leaf=12,random_state=17)
                tree.fit(d.loc[mask,cols],(d.Y_mm-a.max(1))[mask],sample_weight=weights[mask]/weights[mask].mean())
                joblib.dump((cols,tree),dest/'tree.joblib')
                add('Boosted trees',np.maximum(0,a.max(1)+tree.predict(d[cols])))
                sides,_=matched.train_net(d,cols,arrays,weights,'Data-only MLP',dest,p)
                add('Data-only MLP',sides.max(1))
            add('Frozen shape',(a+b*(n1**p-n0**p)[:,None]*t[:,None]**1.5606).max(1))
            gaincols=[c for c in cols+old.FEM_FEATURES if c not in ('count_target','horizon_years')]
            for name,prior in [('Generic',.4791),('MnROAD',p)]:
                folder=dest/name;folder.mkdir(exist_ok=True)
                sides,meta=matched.train_net(d,gaincols,arrays,weights,'PINN',folder,prior)
                pd.DataFrame(meta).to_csv(folder/'fit.csv',index=False)
                add(name,sides.max(1))
            d.to_csv(dest/'inputs.csv',index=False)
    out=pd.concat(allpred,ignore_index=True)
    out['observed_change']=np.where(out['mode']=='anchored',out.Y_mm-out.anchor,np.nan)
    out['predicted_change']=np.where(out['mode']=='anchored',out.prediction_mm-out.anchor,np.nan)
    out.to_csv(H/'paired.csv.gz',index=False)
if __name__=='__main__':run()
