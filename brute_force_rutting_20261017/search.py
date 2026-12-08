"""Reproducible search; final physical-section labels accessed only after selection."""
from pathlib import Path
import argparse,hashlib,json,time,sys,warnings
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from catboost import CatBoostRegressor
import joblib
warnings.filterwarnings('ignore',category=UserWarning)
R=Path(__file__).resolve().parent; O=R/'run_001'

def weights(d):
    w=1/d.groupby('physical_id').physical_id.transform('size').to_numpy(float); return w/w.mean()

def metrics(d,p):
    y=d.target_mm.to_numpy(); w=weights(d); err=p-y
    return dict(RMSE_mm=float(np.sqrt(np.average(err**2,weights=w))),MAE_mm=float(np.average(abs(err),weights=w)),R2=float(1-np.sum(w*err**2)/np.sum(w*(y-np.average(y,weights=w))**2)),rows=len(d),sections=d.physical_id.nunique())

class Encoder:
    def __init__(self,cols,mode): self.cols=cols;self.mode=mode
    def numeric(self,d):
        x=d[[c for c in self.cols if c!='region']].to_numpy(float)
        log=np.sign(x)*np.log1p(abs(x))
        return x if self.mode=='raw' else log if self.mode=='log' else np.column_stack([x,log])
    def fit(self,d):
        self.imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True); self.scale=StandardScaler()
        self.scale.fit(self.imp.fit_transform(self.numeric(d)))
        self.cat=OneHotEncoder(handle_unknown='ignore',sparse_output=False);self.cat.fit(d[['region']]); return self
    def transform(self,d): return np.column_stack([self.scale.transform(self.imp.transform(self.numeric(d))),self.cat.transform(d[['region']])])

class Deep(torch.nn.Module):
    def __init__(self,n,c):
        super().__init__(); w=c['width']; self.kind=c['architecture']; self.input=torch.nn.Linear(n,w)
        self.blocks=torch.nn.ModuleList([torch.nn.Linear(w,w) for _ in range(c['depth'])]); self.drop=torch.nn.Dropout(c['dropout']); self.output=torch.nn.Linear(w,1)
        if self.kind=='gated': self.gates=torch.nn.ModuleList([torch.nn.Linear(w,w) for _ in self.blocks])
        self.act=torch.nn.Tanh() if c['activation']=='tanh' else torch.nn.SiLU()
    def forward(self,x):
        h=self.act(self.input(x))
        for j,b in enumerate(self.blocks):
            z=self.drop(self.act(b(h)))
            if self.kind=='residual': h=(h+z)/np.sqrt(2)
            elif self.kind=='gated':
                g=torch.sigmoid(self.gates[j](h));h=g*z+(1-g)*h
            else: h=z
        return self.output(h).ravel()

def fit_model(d,config,cols):
    enc=Encoder(cols,config['features']).fit(d);x=enc.transform(d);y=d.target_mm.to_numpy(float);w=weights(d); c=config
    yt=np.log1p(y) if c['target']=='log' else y
    if c['family']=='deep':
        torch.manual_seed(c['seed']); net=Deep(x.shape[1],c); mu=yt.mean();sd=max(yt.std(),1e-5)
        xx=torch.tensor(x,dtype=torch.float32); yy=torch.tensor((yt-mu)/sd,dtype=torch.float32);ww=torch.tensor(w,dtype=torch.float32)
        opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['decay']);net.train()
        for _ in range(c['epochs']):
            opt.zero_grad();e=net(xx)-yy
            loss=(ww*(e**2 if c['loss']=='mse' else torch.nn.functional.huber_loss(e,torch.zeros_like(e),reduction='none',delta=1.))).mean()
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
        net.eval(); model=dict(state={k:v.detach().cpu() for k,v in net.state_dict().items()},n=x.shape[1],mean=mu,scale=sd)
    else:
        if c['family']=='catboost': model=CatBoostRegressor(iterations=c['iterations'],depth=c['depth'],learning_rate=c['lr'],l2_leaf_reg=c['l2'],random_seed=c['seed'],verbose=False,thread_count=2,allow_writing_files=False,loss_function='RMSE')
        elif c['family']=='extra': model=ExtraTreesRegressor(n_estimators=240,max_features=c['max_features'],min_samples_leaf=c['leaf'],max_depth=c['depth'],random_state=c['seed'],n_jobs=2)
        elif c['family']=='hist':model=HistGradientBoostingRegressor(max_iter=250,max_leaf_nodes=c['leaves'],l2_regularization=c['l2'],learning_rate=c['lr'],min_samples_leaf=c['leaf'],early_stopping=False,random_state=c['seed'])
        elif c['family']=='svr':model=SVR(C=c['C'],gamma=c['gamma'],epsilon=c['epsilon'])
        else: model=Ridge(alpha=c['alpha'])
        model.fit(x,yt,sample_weight=w)
    return dict(encoder=enc,model=model,config=c)

def predict(b,d):
    x=b['encoder'].transform(d); c=b['config'];m=b['model']
    if c['family']=='deep':
        net=Deep(m['n'],c);net.load_state_dict(m['state']);net.eval()
        with torch.no_grad():p=net(torch.tensor(x,dtype=torch.float32)).numpy()*m['scale']+m['mean']
    else:p=m.predict(x)
    if c['target']=='log': p=np.expm1(np.clip(p,-10,10))
    return np.maximum(p,0)

def configurations():
    rng=np.random.default_rng(17102026);cs=[]
    def pick(v): return v[int(rng.integers(len(v)))]
    for i in range(96):
        cs.append(dict(family='deep',architecture=pick(['mlp','residual','gated']),width=pick([16,32,64,96]),depth=pick([1,2,3,4]),activation=pick(['tanh','silu']),dropout=pick([0.,.1,.25]),lr=pick([.001,.003,.01]),decay=pick([.001,.01,.1,1.]),epochs=pick([100,200,400]),loss=pick(['mse','huber']),features=pick(['raw','log','both']),target=pick(['raw','log']),seed=17+i))
    for i in range(48):cs.append(dict(family='catboost',iterations=pick([300,600,1000]),depth=pick([3,4,5,6,8]),lr=pick([.02,.05,.1]),l2=pick([1,3,10,30,100]),features=pick(['raw','log']),target=pick(['raw','log']),seed=317+i))
    for i in range(16):cs.append(dict(family='extra',max_features=pick([.5,.8,1.]),leaf=pick([1,2,4,8]),depth=pick([None,5,10,20]),features='raw',target=pick(['raw','log']),seed=517+i))
    for i in range(12):cs.append(dict(family='hist',leaves=pick([5,10,20]),leaf=pick([10,20,40]),l2=pick([1,10,100]),lr=pick([.03,.1]),features='raw',target=pick(['raw','log']),seed=617+i))
    for i in range(12):cs.append(dict(family='svr',C=pick([1.,10.,100.,1000.]),gamma=pick(['scale',.001,.01,.1]),epsilon=pick([.05,.2,.5]),features=pick(['raw','log','both']),target=pick(['raw','log']),seed=717+i))
    for a in [.1,1.,10.,100.]:
        for target in ['raw','log']:cs.append(dict(family='ridge',alpha=a,features='log',target=target,seed=17))
    return cs

def main():
    if O.exists():raise RuntimeError('Existing run preserved; change output path')
    O.mkdir();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    d=pd.read_csv(R/'dataset.csv');cols=json.loads((R/'features.json').read_text());cs=configurations()
    ti,vi=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261018).split(d,groups=d.physical_id)); dev=d.iloc[ti].copy().reset_index(drop=True);test=d.iloc[vi].copy().reset_index(drop=True)
    assert set(dev.physical_id).isdisjoint(test.physical_id)
    folds=list(GroupKFold(3).split(dev,groups=dev.physical_id))
    protocol=dict(configurations=cs,n_trials=len(cs),selection='minimum section-balanced three-fold development OOF RMSE; top-family ensembles also compared using OOF only',test_groups=sorted(test.physical_id.unique()),dev_groups=sorted(dev.physical_id.unique()),no_prior_rut_features=True,high_accuracy_goal='R2 >= 0.8 and RMSE <= 2 mm; aspirational, not a stopping rule that changes the split',limits='192 fixed candidate configurations, no test-guided retuning',data_sha256=hashlib.sha256((R/'dataset.csv').read_bytes()).hexdigest())
    (O/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2));dev[['row_id','physical_id']].to_csv(O/'development_ids.csv',index=False);test[['row_id','physical_id']].to_csv(O/'reserved_ids.csv',index=False)
    scores=[];oof={};start=time.monotonic()
    for k,c in enumerate(cs):
        pred=np.zeros(len(dev))
        for train,valid in folds:
            a,z=dev.iloc[train],dev.iloc[valid];assert set(a.physical_id).isdisjoint(z.physical_id)
            model=fit_model(a,c,cols);pred[valid]=predict(model,z)
        assert np.isfinite(pred).all();oof[str(k)]=pred;scores.append(dict(trial=k,family=c['family'],seconds=time.monotonic()-start,**metrics(dev,pred),config=json.dumps(c)))
        pd.DataFrame(scores).to_csv(O/'search_scores.csv',index=False)
        if k%8==0:print(f"Trial {k+1}/{len(cs)}: {c['family']}; best CV RMSE={min(s['RMSE_mm'] for s in scores):.3f}; elapsed={time.monotonic()-start:.0f}s",flush=True)
    sc=pd.DataFrame(scores);best=int(sc.sort_values('RMSE_mm').iloc[0].trial)
    # Restrict ensemble pool to best model per family, then choose ensemble size using development only.
    family_best=sc.sort_values('RMSE_mm').drop_duplicates('family').trial.astype(int).tolist();candidates=[('single',[best])]
    for n in range(2,len(family_best)+1):candidates.append((f'ensemble_{n}',family_best[:n]))
    deep_best=int(sc[sc.family=='deep'].sort_values('RMSE_mm').iloc[0].trial)
    candidates.append(('deep_only',[deep_best]));rank=[]
    for name,ids in candidates:rank.append(dict(name=name,trials=ids,**metrics(dev,np.mean([oof[str(i)] for i in ids],axis=0))))
    winner=min(rank,key=lambda v:v['RMSE_mm']);(O/'SELECTION_BEFORE_TEST.json').write_text(json.dumps(dict(winner=winner,candidates=rank,best_deep=deep_best),indent=2))
    pd.DataFrame(oof).assign(row_id=dev.row_id).to_csv(O/'development_oof.csv',index=False)
    # Selection is fixed above. Test outcomes are first scored below and cannot change chosen IDs.
    selected=sorted(set(winner['trials']+[deep_best]));bundles={};preds={}
    for k in selected:
        b=fit_model(dev,cs[k],cols);bundles[k]=b;joblib.dump(b,O/f'trial_{k}.joblib');preds[k]=predict(b,test)
    prediction=np.mean([preds[k] for k in winner['trials']],axis=0)
    baseline=float(np.average(dev.target_mm,weights=weights(dev)))
    out=test[['row_id','section_id','physical_id','origin_date','target_date','target_mm']].copy();out['selected_prediction_mm']=prediction;out['deep_prediction_mm']=preds[deep_best];out['training_mean_mm']=baseline
    out.to_csv(O/'reserved_predictions.csv',index=False)
    results={name:metrics(test,p) for name,p in [('selected',prediction),('best_deep',preds[deep_best]),('training_mean',np.full(len(test),baseline))]};(O/'reserved_metrics.json').write_text(json.dumps(results,indent=2))
    # Deployment bundle remains development-trained to preserve exact replay of reserved performance.
    joblib.dump(dict(models=[bundles[k] for k in winner['trials']],features=cols,selection=winner),O/'predictor.joblib')
    poisoned=test.copy();poisoned['target_mm']=1e9
    assert np.allclose(prediction,np.mean([predict(bundles[k],poisoned) for k in winner['trials']],axis=0))
    replay=joblib.load(O/'predictor.joblib');assert np.allclose(prediction,np.mean([predict(b,test) for b in replay['models']],axis=0))
    forbidden=[c for c in cols if any(s in c.lower() for s in ['anchor','rut','target','baseline','previous','fem'])];assert not forbidden
    (O/'checks.json').write_text(json.dumps(dict(no_forbidden_features=True,physical_group_separation=True,checkpoint_replay=True,target_poison_invariance=True,finite_predictions=True,selected_before_test=True),indent=2))
    print(json.dumps(dict(selection=winner,reserved=results,total_seconds=time.monotonic()-start),indent=2),flush=True)
if __name__=='__main__':main()
