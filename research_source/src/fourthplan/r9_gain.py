"""Antisymmetric prediction of signed C-continuation gains with an intervenable concept term."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

SIZES=(5,6,4,4,4)
class GainNet(nn.Module):
    def __init__(self,width,hidden=32):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(width,hidden),nn.Tanh())
        self.pair=nn.Sequential(nn.Linear(hidden*2+1,hidden),nn.Tanh())
        self.numeric=nn.Linear(hidden,1)
        self.concepts=nn.Linear(hidden,sum(SIZES))
        self.slopes=nn.Linear(hidden,sum(SIZES))
    def ordered(self,a,b,same,clamp=None):
        x,y=self.encode(a),self.encode(b)
        h=self.pair(torch.cat((y-x,(x+y)*.5,same),dim=-1))
        logits=self.concepts(h)
        parts=logits.split(SIZES,dim=-1)
        probs=torch.cat([p.softmax(dim=-1) for p in parts],dim=-1) if clamp is None else clamp
        generic=self.numeric(h).squeeze(-1)
        correction=(self.slopes(y-x)*probs).sum(dim=-1)/len(SIZES)
        return generic+correction,parts,probs,generic,correction
    def forward(self,a,b,same,mixed=None):
        left=self.ordered(a,b,same,None if mixed is None else mixed[0])
        right=self.ordered(b,a,same,None if mixed is None else mixed[1])
        return (left[0]-right[0])*.5,left,right

class GainPredictor:
    def __init__(self,model,intervention='predicted'):
        data=torch.load(model,map_location='cpu',weights_only=False) if 'weights_only' in __import__('inspect').signature(torch.load).parameters else torch.load(model,map_location='cpu')
        self.stats=data['stats']; self.net=GainNet(len(self.stats['mean']));self.net.load_state_dict(data['state']);self.net.eval()
        self.threshold=data['threshold'];self.mean=torch.tensor(data['concept_mean'],dtype=torch.float32)
        self.intervention=intervention;self.clamp_bank=data.get('clamp_bank',[])
    def inputs(self,rows):
        a=torch.as_tensor(np.asarray(rows),dtype=torch.float32)
        return ((a-torch.tensor(self.stats['mean']))/torch.tensor(self.stats['scale'])).clamp(-6.,6.)
    def predict(self,actions,eligible,reference,conditioning_count=None):
        from .r9_pair import vector,order,fields,ORDER
        js=[m for m in eligible if m!=reference]; out={reference:0.}
        if not js:return reference,out,[]
        b=actions[reference];aa=self.inputs([vector(b)]*len(js));bb=self.inputs([vector(actions[j]) for j in js])
        same=torch.tensor([[float(b['actor_slot']==actions[j]['actor_slot'] and b['actor_slot']!=0)] for j in js])
        with torch.no_grad():
            delta,left,right=self.net(aa,bb,same)
            clamp=None
            if self.intervention=='mean':
                clamp=(self.mean.expand(len(js),-1),self.mean.expand(len(js),-1))
            elif self.intervention=='swap':
                # Same feasible-count stratum, different training recording by construction on development.
                count=conditioning_count if conditioning_count is not None else len(eligible)
                bank=[r for r in self.clamp_bank if r['eligible']==count] or self.clamp_bank
                if bank:
                    key=int(abs(float(aa.sum()+bb.sum()))*1000)
                    l=[bank[(key+i)%len(bank)] for i in range(len(js))]
                    clamp=tuple(torch.tensor([v[name] for v in l]) for name in ('forward','reverse'))
            elif self.intervention=='arrival':
                l,r=left[2].clone(),right[2].clone();offset=sum(SIZES[:3])
                for i,j in enumerate(js):
                    for activ,ordered in ((l,(b,actions[j])),(r,(actions[j],b))):
                        for pos,act in enumerate(ordered):
                            category=order(fields(act))
                            if category=='missing':continue
                            start=offset+pos*4;activ[i,start:start+4]=0.;activ[i,start+ORDER.index(category)]=1.
                clamp=l,r
            if clamp is not None:delta,left,right=self.net(aa,bb,same,clamp)
            if self.intervention=='zero':delta=torch.zeros_like(delta)
            out.update({j:float(v) for j,v in zip(js,delta)})
        winner=max(sorted(js),key=out.get)
        return (winner if out[winner]>self.threshold else reference),out,left[2].tolist()
