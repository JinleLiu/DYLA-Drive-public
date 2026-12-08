"""Compare each visible target against one request. No target ID or label is passed as a feature."""
from pathlib import Path
import json,random,time,sys
import torch,numpy as np
from common33 import read,put,digest,sha
from peft import get_peft_model,PeftModel,LoraConfig
from transformers import AutoModelForCausalLM,AutoTokenizer
R=Path('r36')
SYS="Judge whether the proposed contract fulfils the driving request. A normal-speed clause can refer to a different location from a slow-inspection clause. An operation continues until the rear of the vehicle passes the specified downstream boundary. Reply Yes or No."
def menu(p):
    return [dict(target_handle=t['handle'],activation_predicate='task_accepted' if p['capability']=='object' else 'approach_and_enter_bound_segment',
                 release_predicate='rear_clears_downstream_boundary',fallback='native_protection') for t in p['available_targets']]
def pair_text(p):
    targets=p['available_targets']
    order=sorted(range(len(targets)),key=lambda i:targets[i]['start_m'])
    if len(order)!=2:raise ValueError('Expected two observed targets')
    # Resolve the geometric ordering once from public geometry, identically for either request.
    facts='\n'.join(f"{t['handle']} is a {t['kind']} from {t['start_m']:.1f} to {t['end_m']:.1f} metres ahead." for t in targets)
    result=[]
    for i,t in enumerate(targets):
        rank="first, closer to the vehicle and upstream of the other" if i==order[0] else "second, farther from the vehicle and downstream of the other"
        action="Slow only in this strip and release when the rear clears its end." if p['capability']=='segment' else "Hold the reduced speed from here until the rear passes this object."
        result.append("Map and observed targets:\n"+facts+"\nDriving request: "+p['instruction_en']+"\nProposed contract: "+action+" The bound target is "+rank+".\nDoes this contract satisfy the request?")
    return result
def output(model,tok,rows,grad=False):
    texts=[tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=t)],tokenize=False,add_generation_prompt=True)+'\nAnswer:' for row in rows for t in pair_text(row['public'])]
    l=[tok.encode(' '+k,add_special_tokens=False) for k in ('No','Yes')];assert all(len(x)==1 for x in l)
    ids=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(model.device)
    logits=model(**ids,use_cache=False).logits[torch.arange(len(texts),device=model.device),ids.attention_mask.sum(1)-1][:,[x[0] for x in l]].float()
    scores=(logits[:,1]-logits[:,0]).view(-1,2)
    if grad:
        y=torch.tensor([menu(r['public']).index(r['gold']) for r in rows],device=model.device)
        return torch.nn.functional.cross_entropy(scores,y)
    pairs=scores.tolist()
    return [dict(input=digest(r['public']),scores=q,contract=menu(r['public'])[int(q[1]>q[0])] if r['public']['instruction_en'].strip() else
                     dict(target_handle=None,activation_predicate='none',release_predicate='none',fallback='native_protection')) for r,q in zip(rows,pairs)]
def evaluate(model,tok,rows):
    out=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(rows),6):
            t=time.perf_counter();val=output(model,tok,rows[i:i+6]);elapsed=time.perf_counter()-t
            out+= [dict(r,batch_seconds=elapsed) for r in val]
    ok=[x['contract']==r['gold'] for x,r in zip(out,rows) if 'gold' in r]
    return dict(n=len(out),correct=sum(ok),predictions=out)
def load():
    spec=read('r34/resources/model_deepseek.json');tok=AutoTokenizer.from_pretrained(spec['root'],local_files_only=True,padding_side='right')
    tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(spec['root'],torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda()
    return model,tok,spec
def train(seed):
    out=R/'models'/('pointwise_'+str(seed));out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);random.seed(seed)
    train,dev=(read(R/'registration'/('composite_'+s+'.json.gz')) for s in ['train','dev'])
    assert set(r['parent'] for r in train).isdisjoint(r['parent'] for r in dev)
    base,tok,spec=load();initial=evaluate(base,tok,dev);put(out/'base.json.gz',initial)
    # Only adapt where the frozen language model leaves errors in this wording distribution.
    if initial['correct']==len(dev):
        put(out/'SELECT.json',dict(source=sha(__file__),base=spec['revision'],configuration='frozen',steps=0,seed=seed));return
    m=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj','o_proj'],bias='none'))
    m.enable_input_require_grads();m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=6e-5)
    best=initial['correct'];history=[];steps=0
    for epoch in range(1,5):
        order=list(range(len(train)));random.Random(seed+epoch).shuffle(order);losses=[]
        for i in range(0,len(order),4):
            m.train();opt.zero_grad(set_to_none=True);loss=output(m,tok,[train[j] for j in order[i:i+4]],True)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();steps+=1;losses.append(loss.item())
        d=evaluate(m,tok,dev);history.append(dict(epoch=epoch,steps=steps,correct=d['correct'],loss=np.mean(losses)))
        put(out/'curve.json',history);m.save_pretrained(out/'last')
        if d['correct']>best:
            best=d['correct'];put(out/'dev.json.gz',d);m.save_pretrained(out/'selected');put(out/'best.json',history[-1])
        if best==len(dev):break
    if (out/'selected').is_dir():
        del opt,m,base;import gc;gc.collect();torch.cuda.empty_cache()
        b,tok,_=load();m=PeftModel.from_pretrained(b,out/'selected')
        val=evaluate(m,tok,dev);old=read(out/'dev.json.gz')
        assert [r['contract'] for r in val['predictions']]==[r['contract'] for r in old['predictions']]
        adapter=sha(out/'selected/adapter_model.safetensors')
    else:adapter=None
    put(out/'SELECT.json',dict(source=sha(__file__),base=spec['revision'],configuration='lora' if adapter else 'frozen',seed=seed,steps=steps,adapter=adapter,
            initial_correct=initial['correct'],selected_correct=best,n_dev=len(dev),n_train=len(train),train_hash=sha(R/'registration/composite_train.json.gz'),dev_hash=sha(R/'registration/composite_dev.json.gz')))
if __name__=='__main__':train(int(sys.argv[1]))
