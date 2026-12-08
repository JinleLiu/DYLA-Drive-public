"""One A100 model and a private synchronous interface for observed candidate selection."""
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import subprocess
import sys
import time
from datetime import datetime, timezone
from paths32 import R, F, read, put, sha
from language_service31 import render as historical_prompt, canonical, digest

WEIGHT = 'efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689'
SAMPLING = dict(temperature=0., top_p=1., top_k=40, seed=17)
GUIDE = """Select one currently available motion for the next planner interval. ID letters are arbitrary. Use the current and past observations and the actual controller preview. A moving vehicle may continue; a stopped vehicle may start when lawful and clear. Evaluate legal forward travel, direction, nearby road users, their relative motion and clearance, stopping room, and the quality of the complete motion. An unknown map association is uncertain. Distances are metres, speeds m/s and times seconds. The four-second preview describes a candidate, not a promise about the next observation. The ordinary controller continues to enforce protection. Return exactly one listed ID."""
def request(p, timeout=120):
    addr=os.environ.get('DYLA_R32_LANGUAGE_SOCKET') or read(F/'decoder.json')['socket']
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as con:
        con.settimeout(timeout);con.connect(addr)
        con.sendall((canonical(p)+'\n').encode())
        with con.makefile('rb') as s:
            data=s.readline(2**21)
    if not data:
        raise ConnectionError('decoder closed without a complete record')
    return json.loads(data)

def serve():
    from jinja2 import Environment, StrictUndefined
    from llama_cpp import Llama, LlamaGrammar, llama_supports_gpu_offload
    profile=read('r9/provenance/offline_teacher.json')
    checkpoint=Path(profile['path'])
    run=read(R/'RUN_CONTEXT.json')['run_id']
    lock=(F/'locks/decoder').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert llama_supports_gpu_offload() and checkpoint.stat().st_size==profile['bytes'] and sha(checkpoint)==WEIGHT
    model=Llama(model_path=str(checkpoint),n_gpu_layers=-1,n_ctx=4096,n_batch=256,n_threads=2,seed=17,verbose=False)
    template=model.metadata['tokenizer.chat_template']
    env=Environment(undefined=StrictUndefined)
    chat=env.from_string(template)
    def native(messages,thinking):
        return chat.render(messages=messages,tools=None,add_generation_prompt=True,enable_thinking=thinking)
    demo=[{'role':'system','content':'Select a motion.'},{'role':'user','content':'A or B?'}]
    off,on=native(demo,False),native(demo,True)
    assert off!=on and '</think>' in off and '</think>' not in on
    put(F/'gguf_template.json',dict(native_template=template,template_sha256=digest(template.encode()),
        thinking_false_demo=off,thinking_true_demo=on,token_eos=model.token_eos(),token_bos=model.token_bos(),
        tokenizer_add_bos=model.metadata.get('tokenizer.ggml.add_bos_token'),library=importlib.metadata.version('llama-cpp-python')))
    addr=str((Path(os.environ['TMPDIR']).resolve()/'r32.s').relative_to(Path.cwd()))
    metadata=dict(run_id=run,weight=WEIGHT,model=profile['model'],pid=os.getpid(),host=socket.gethostname(),
        socket=addr,template_sha256=digest(template.encode()),code=sha(__file__),sampling=SAMPLING,
        started_utc=datetime.now(timezone.utc).isoformat(),gpu_layers=-1)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            t=time.monotonic()
            try:
                p=json.loads(self.rfile.readline(2**20))
                op=p['op']
                if op=='status':
                    out=dict(ok=True,**{k:metadata[k] for k in ('run_id','weight','model','code','template_sha256','host')})
                elif op=='close':
                    assert p['run_id']==run
                    out=dict(ok=True);self.server.finished=True
                else:
                    assert p['op']=='infer' and p['format'] in ('historical','id','explain')
                    historical=p['format']=='historical'
                    if historical:
                        assert 'request' in p and 1<=len(p['request']['contracts'])<=24
                        prompt=historical_prompt(p['request'])
                        variants=[canonical(row) for row in p['request']['contracts']]
                        grammar='root ::= '+' | '.join(json.dumps(x) for x in variants)
                    else:
                        observation=p['observation']
                        ids=[c['id'] for c in observation['candidates']]
                        assert len(set(ids))==len(ids) and 2<=len(ids)<=3 and all(re.fullmatch('[A-C]',v) for v in ids)
                        instruction=GUIDE
                        if p['format']=='explain':
                            instruction=GUIDE.rsplit('Return exactly',1)[0]+'Write one short sentence about visible evidence, then end on a new line with PICK followed by a space and the chosen ID.'
                        prompt=native([dict(role='system',content=instruction),dict(role='user',content=canonical(observation))],False)
                        grammar=None if p['format']=='explain' else 'root ::= '+' | '.join(json.dumps(x) for x in ids)
                    tokens=model.tokenize(prompt.encode(),add_bos=True,special=True)
                    limit=120 if historical else 112 if grammar is None else 8
                    if len(tokens)+limit>4096:
                        raise ValueError('input exceeds fixed context limit')
                    opts=dict(SAMPLING, max_tokens=limit)
                    if grammar is not None:opts['grammar']=LlamaGrammar.from_string(grammar,verbose=False)
                    start=time.time()
                    ans=model(tokens,**opts)
                    raw=ans['choices'][0]['text']
                    if historical:
                        try: parsed=json.loads(raw)
                        except ValueError:parsed=None
                        valid=parsed in p['request']['contracts']
                    elif grammar is not None:
                        parsed=raw.strip();valid=parsed in ids
                    else:
                        match=re.search(r'(?:^|\n)PICK ([A-C])\s*$',raw)
                        parsed=match.group(1) if match else None
                        valid=parsed in ids
                    out=dict(ok=True,valid=valid,raw=raw,parsed=parsed,grammar=grammar,
                             rendered=prompt,input_tokens=tokens,usage=ans['usage'],weight=WEIGHT,
                             template_sha256=metadata['template_sha256'],request_sha256=digest(p),sampling=SAMPLING,
                             service=metadata['host'],started_epoch=start,seconds=time.monotonic()-t,cache_hit=False)
            except Exception as ex:
                out=dict(ok=False,error=type(ex).__name__+': '+str(ex),seconds=time.monotonic()-t)
            self.wfile.write((canonical(out)+'\n').encode())
    class Server(socketserver.UnixStreamServer):
        request_queue_size=20
    with Server(addr,Handler) as server:
        os.chmod(addr,0o600);server.finished=False
        put(F/'decoder.json',metadata)
        print('READY',metadata['model'],metadata['template_sha256'],flush=True)
        while not server.finished:server.handle_request()
    Path(addr).unlink(missing_ok=True)
    model.close()
    put(F/'decoder_closed.json',dict(run_id=run,pid=os.getpid(),at=time.time()))

def launch():
    (F/'locks').mkdir(exist_ok=True,parents=True)
    if (F/'decoder.json').exists():
        try:
            if request(dict(op='status'),3)['ok']:return
        except OSError:pass
    log=F/('decoder_start_'+str(time.time_ns())+'.log')
    command=['.venv/bin/python','-B','scripts/run_checked.py','--label','R10_R32_decoder','--','.venv/bin/python','-B',__file__,'serve']
    with log.open('x') as out:
        proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=out,start_new_session=True)
    put(F/'decoder_launch.json',dict(wrapper=proc.pid,command=command,log=str(log)))
    print(proc.pid,log)
if __name__=='__main__':
    if sys.argv[1]=='serve':serve()
    elif sys.argv[1]=='launch':launch()
    elif sys.argv[1]=='status':print(request(dict(op='status')))
    elif sys.argv[1]=='close':print(request(dict(op='close',run_id=read(R/'RUN_CONTEXT.json')['run_id'])))
