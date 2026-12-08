"""Keep the author's planner and pretrained encoder / decoder in their own module namespace."""
import hashlib,sys
from pathlib import Path
from omegaconf import OmegaConf
def create(seed=None):
    root=Path('r6/external/dtpp').resolve()
    sys.path.insert(0,str(root))
    from planner import Planner
    ckpt=root/'base_model.pth'
    planner=Planner(str(ckpt),'cuda')
    if seed is not None:
        import random,numpy as np,torch,trajectory_tree_planner
        np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        class CountingRNG(random.Random):
            def sample(self,*args,**kwargs):
                planner.native_sample_calls+=1
                return super().sample(*args,**kwargs)
        planner.native_sample_calls=0
        trajectory_tree_planner.random=CountingRNG(seed)
    return planner,OmegaConf.create(dict(python_sampler_seed=seed,planner='MCZhi/DTPP.Planner',commit='4d721b634c7e0e5b6c6be867c1f8cc456d5d11b7',checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),device='cuda',render=False))

