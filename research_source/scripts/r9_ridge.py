"""Weighted signed differences on the same causal features, fixed L2 coefficient and shared threshold."""
import numpy as np
from r5_io import read
from fourthplan.r9_pair import vector
class Ridge:
    def __init__(self,data):self.data=data
    @classmethod
    def load(cls,path):return cls(read(path))
    def design(self,x,y):
        m,s=self.data['stats']['mean'],self.data['stats']['scale']
        return np.clip((np.asarray(y)-m)/s,-6,6)-np.clip((np.asarray(x)-m)/s,-6,6)
    def predict(self,actions,eligible,b):
        pred={b:0.}
        for j in sorted(eligible):
            if j!=b:pred[j]=float(self.design(vector(actions[b]),vector(actions[j]))@self.data['coef'])
        pick=max(pred,key=pred.get)
        return pick if pred[pick]>self.data['threshold'] else b,pred,[]
def train_ridge(train,tg,val,vg,stats):
    from r9_fit import probabilities,score
    model=Ridge(dict(stats=stats));alpha=.1
    x=model.design([r['x'] for r in train],[r['y'] for r in train])
    weights=probabilities(train)
    w=np.linalg.solve(x.T@(weights[:,None]*x)+alpha*np.eye(x.shape[1]),x.T@(weights*np.array([r['delta'] for r in train])))
    pred=model.design([r['x'] for r in val],[r['y'] for r in val])@w
    return dict(model='ridge',stats=stats,coef=w.tolist(),l2=alpha,intercept=0,threshold=None,
                validation={str(t):score(vg,val,pred,t) for t in (0,.5,1,2)})
