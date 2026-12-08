import numpy as np
import torch
from torch import nn
SEEDS=(17,29,43)
SIDES=["LLH_DEPTH_WIRE_REF_MEAN","RLH_DEPTH_WIRE_REF_MEAN"]
class RutNet(nn.Module):
    def __init__(self, n_features, physics):
        super().__init__()
        self.physics=physics
        self.net=nn.Sequential(nn.Linear(n_features,24),nn.SiLU(),nn.Linear(24,16),
                               nn.SiLU(),nn.Linear(16,1 if physics else 2))
        self.exponent_shift=nn.Parameter(torch.zeros(())) if physics else None

    def exponent(self):
        return .05 + 1.35*torch.sigmoid(self.exponent_shift - .763631)

    def forward(self, x, initial, basis, count0, count1, temp):
        output=self.net(x)
        if self.physics:
            # Exact integration of dA/dn = gain * p * (n+.01)^(p-1) * theta^1.5606.
            # The equilibrium displacement field scales linearly with A.
            p=self.exponent()
            move=(count1+.01).pow(p)-(count0+.01).pow(p)
            gain=torch.nn.functional.softplus(output)
            return initial + basis * gain * move[:,None] * temp[:,None].pow(1.5606)
        return initial + 6*output


def train_net(d, columns, arrays, weights, method, out, prior):
    train=d.evaluation_role.eq("training").to_numpy()
    dev=d.evaluation_role.eq("development").to_numpy()
    raw=d[columns].to_numpy()
    mean=np.nanmedian(raw[train],axis=0)
    values=np.where(np.isfinite(raw),raw,mean)
    scale=np.maximum(values[train].std(axis=0),1e-6)
    x=tensor(np.clip((values-mean)/scale,-6,6))
    target=tensor(d[SIDES])
    mask=torch.from_numpy(train)
    check=torch.from_numpy(dev)
    w=tensor(weights[train])
    wd=tensor(weights[dev])
    predictions=[]
    records=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=RutNet(x.shape[1],method=="PINN")
        optimizer=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.04)
        best_score=np.inf
        for step in range(401):
            if step%5==0:
                with torch.no_grad():
                    valid=model(x[check],*(a[check] for a in arrays)).clamp(min=0)
                    err=valid.max(dim=1).values-target[check].max(dim=1).values
                    score=(wd*err.square()).sum()/wd.sum()
                    if score < best_score:
                        best_score=float(score)
                        best_step=step
                        best={k:v.detach().clone() for k,v in model.state_dict().items()}
            pred=model(x[mask],*(a[mask] for a in arrays))
            residual=pred-target[mask]
            loss=(w*residual.square().mean(dim=1)).sum()/w.sum()
            if model.physics:
                loss=loss+10*(model.exponent()-prior).square()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        info=dict(state_dict=best,columns=columns,median=mean.tolist(),scale=scale.tolist(),
                  method=method)
        path=out/f"{method}_{seed}.pt"
        torch.save(info,path)
        checkpoint=torch.load(path,weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        with torch.no_grad():
            result=model(x,*arrays).clamp(min=0).numpy()
        assert np.isfinite(result).all()
        if model.physics:
            assert np.all(result>=arrays[0].numpy()-1e-6)
            # Zero equivalent axle loading produces zero permanent increment.
            with torch.no_grad():
                frozen=model(x,arrays[0],arrays[1],arrays[2],arrays[2],arrays[4])
            assert torch.equal(frozen,arrays[0])
            with torch.no_grad():
                longer=model(x,arrays[0],arrays[1],arrays[2],arrays[3]+1.,arrays[4])
            assert torch.all(longer >= torch.from_numpy(result)-1e-6)
        predictions.append(result)
        records.append(dict(method=method,seed=seed,step=best_step,dev_mse=best_score,
                            exponent=float(model.exponent().detach()) if model.physics else None))
    return np.mean(predictions,axis=0),records


def tensor(x):
    return torch.tensor(np.asarray(x),dtype=torch.float32)


