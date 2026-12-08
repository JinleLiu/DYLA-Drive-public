"""Small option critic. Identical architecture for numeric and language-supervised learners."""
from pathlib import Path
import json
import numpy as np
from .r8_schema import NAMES

D=len(NAMES)
SEM=(6,7,6,3,1)

def matrix(features):
    data=np.zeros((5,D),dtype=np.float32);valid=np.zeros(5,dtype=bool)
    for k,v in features.items():data[int(k),:len(v)]=v;valid[int(k)]=True
    return data,valid

def definition():
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.context=nn.Sequential(nn.Linear(2*D,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
            self.semantic=nn.Linear(48,sum(SEM))
            self.value=nn.Sequential(nn.Linear(48+sum(SEM)+2*D+5,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,12))
        def forward(self,f,valid):
            mask=valid.unsqueeze(-1)
            mean=(f*mask).sum(1)/mask.sum(1).clamp(min=1)
            z=self.context(torch.cat((f[:,0],mean),dim=-1))
            semantic=self.semantic(z).split(SEM,dim=-1)
            latent=torch.cat([torch.softmax(v,dim=-1) for v in semantic[:-1]]+[torch.sigmoid(semantic[-1])],dim=-1)
            state=torch.cat((z,latent),dim=-1)[:,None].expand(-1,5,-1)
            onehot=torch.eye(5,device=f.device)[None].expand(f.shape[0],-1,-1)
            y=self.value(torch.cat((state,f,f-f[:,0:1],onehot),dim=-1))
            # Signed gain in [-1,1], native reference exactly zero.
            return torch.tanh(y-y[:,0:1]),semantic
    return Net()

class Critic:
    def __init__(self,net,stats,blend,feature_version):
        self.net=net.eval();self.mean=np.array(stats['mean'],np.float32);self.scale=np.array(stats['scale'],np.float32)
        self.blend=blend;self.feature_version=feature_version
    @classmethod
    def load(cls,directory,method):
        import torch
        parts=method.replace('NoPluto','').split('-');kind=parts[0];seed=int(parts[1]) if len(parts)>1 else 803
        base=Path(directory);meta=json.loads((base/(kind+'_'+str(seed)+'.json')).read_text())
        net=definition();net.load_state_dict(torch.load(base/meta['weight'],map_location='cpu',weights_only=True))
        config=base/'choice.json';blend=json.loads(config.read_text())['fixed_blend'] if config.is_file() else 0.
        return cls(net,meta['stats'],blend,meta['feature_version'])
    def predict(self,features):
        from .r8_quality import fixed_score
        import torch
        f,valid=matrix(features);normalized=np.clip((f-self.mean)/self.scale,-6,6)
        with torch.inference_mode():y,_=self.net(torch.from_numpy(normalized[None]),torch.from_numpy(valid[None]))
        fixed0=fixed_score(f[0],self.feature_version)
        return {m:float(y[0,m,0])*(1-self.blend)+self.blend*(fixed_score(v,self.feature_version)-fixed0) for m,v in features.items()}
