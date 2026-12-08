"""English target grounding using the published packet and candidate-order contract."""
import hashlib
import json
import math

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()

def menu(p):
    return [dict(target_handle=t['handle'],activation_predicate='task_accepted' if p['capability']=='object' else 'approach_and_enter_bound_segment',
                 release_predicate='rear_clears_downstream_boundary',fallback='native_protection') for t in p['available_targets']]

def original_prompts(public):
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

def geometry_facts(packet):
    targets=sorted(packet['available_targets'],key=lambda x:x['start_m'])
    if len(targets)!=2 or not all(t.get('landmark') for t in targets): return []
    marks=[t['landmark'] for t in targets]
    if (marks[0]['kind'],marks[0]['route_s_m'])!=(marks[1]['kind'],marks[1]['route_s_m']): return []
    s=marks[0]['route_s_m']
    return [max(t['start_m']-s,0.,s-t['end_m']) for t in targets]

def prompts(packet):
    messages,targets=original_prompts(packet)
    gaps=geometry_facts(packet)
    if gaps:
        parts=[]
        for i,gap in enumerate(gaps):
            label=['First','Second'][i]
            relation='closer' if gap<gaps[1-i] else 'farther' if gap>gaps[1-i] else 'equidistant'
            parts.append(f"{label} has a {gap:.1f} metre gap to the landmark entrance and is {relation}.")
        head,body=messages[1]['content'].split('Request: ',1)
        messages[1]['content']=head+'Measured route distances: '+' '.join(parts)+'\nRequest: '+body
    return messages,targets

def output(m,tok,rows,grad=False):
    import torch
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

def validate(packet):
    if packet.get('capability') != 'segment' or not isinstance(packet.get('instruction_en'), str):
        raise ValueError('Expected an English segment request.')
    targets = packet.get('available_targets', [])
    if len(targets) != 2 or len({t['handle'] for t in targets}) != 2:
        raise ValueError('Provide exactly two distinct target handles.')
    for t in targets:
        if not (math.isfinite(t['start_m']) and math.isfinite(t['end_m']) and t['start_m'] < t['end_m']):
            raise ValueError('Each target needs finite ordered stations in metres.')
    return packet

def bind(packet, base_path, adapter_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    validate(packet)
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True, padding_side='right')
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True).cuda()
    model = PeftModel.from_pretrained(model, adapter_path).eval()
    with torch.inference_mode():
        return output(model, tok, [{'public':packet}])[0]
