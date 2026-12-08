"""Ground both observable references before choosing a physical target in one forward pass."""
import numpy as np,torch,sys,time,random
from pathlib import Path
from common33 import read,put,sha,digest
from ground36 import menu,load
from peft import LoraConfig,get_peft_model,PeftModel
def prompts(public):
    targets=sorted(public['available_targets'],key=lambda t:t['start_m'])
    descriptions=[]
    for order,t in zip(['First','Second'],targets):
        d=f"{order} is the {t['kind']} spanning {t['start_m']:.1f} to {t['end_m']:.1f} metres. Its current handle is {t['handle']}."
        if t.get('landmark'):
            l=t['landmark'];d+=f" It is {l['relation']} the {l['kind']} at {l['route_s_m']:.1f} metres."
        if t.get('side_at_issue'):d+=f" It is on the {t['side_at_issue']} of the car."
        descriptions.append(d)
    role=("Which strip is to be inspected slowly?" if public['capability']=='segment' else "Which reference must the rear bumper pass before releasing the speed restriction?")
    sysmsg="Read the whole request. The target of the speed restriction may be different from an object or strip mentioned as an exception. First and Second denote the actual order along the route. Return First or Second for the requested target."
    u='Observed references along the legal route:\n'+'\n'.join(descriptions)+'\nRequest: '+public['instruction_en']+'\n'+role
    return [dict(role='system',content=sysmsg),dict(role='user',content=u)],targets
def output(m,tok,rows,grad=False):
    tasks=[prompts(r['public']) for r in rows]
    text=[tok.apply_chat_template(x,tokenize=False,add_generation_prompt=True)+'\nThe requested target in travel order is' for x,_ in tasks]
    lab=[tok.encode(' '+k,add_special_tokens=False) for k in ['First','Second']];assert all(len(x)==1 for x in lab),lab
    ids=tok(text,padding=True,add_special_tokens=False,return_tensors='pt').to(m.device)
    log=m(**ids,use_cache=False).logits[torch.arange(len(rows),device=m.device),ids.attention_mask.sum(1)-1][:,[q[0] for q in lab]].float()
    if grad:
        y=[next(i for i,t in enumerate(targets) if t['handle']==row['gold']['target_handle']) for (_,targets),row in zip(tasks,rows)]
        return torch.nn.functional.cross_entropy(log,torch.tensor(y,device=m.device))
    out=[]
    for row,(_,targets),z in zip(rows,tasks,log.tolist()):
        p=row['public'];h=targets[int(z[1]>z[0])]['handle']
        chosen=next(c for c in menu(p) if c['target_handle']==h) if p['instruction_en'].strip() else dict(target_handle=None,activation_predicate='none',release_predicate='none',fallback='native_protection')
        out.append(dict(input=digest(p),scores=z,contract=chosen))
    return out
