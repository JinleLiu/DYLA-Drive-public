"""One local Unix-socket Qwen service. Each answer is an actual constrained model completion."""
from datetime import datetime,timezone
from pathlib import Path
import fcntl
import hashlib
import importlib.metadata
import json
import os
import socket
import socketserver
import subprocess
import sys
import time
from paths31 import F,R,read,put,sha

GUIDE = """You advise an autonomous vehicle on a closed-loop research simulator. Use only the current numeric observations, the local map corridor, the reachable legal choices and motion history shown below. Distances are metres and timestamps in this input are relative. Current constant-velocity projections are estimates. A currently inactive route red signal is not proof of right of way. Do not assume hidden road users or future observations. Consider which observed actors may occupy the path, their approach and clearance, whether a waiting vehicle can resume, and whether the selected behavior must be short or continue under a predicate. A safe, already moving vehicle should avoid needless stops. Avoid advancing into a blocker. Use only a listed finite contract. Each answer is a JSON array [behavior, actor or null, continue condition, finish condition, abort condition, maximum seconds]. Select the next action and its exit conditions together. The numerical compiler enforces current feasibility and protection, and reevaluates each subsequent observation."""
SAMPLING=dict(seed=17,temperature=0.0,top_p=1.0,n_ctx=4096,n_batch=256,max_tokens=120)
def canonical(o):
    return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(o):
    return hashlib.sha256((o if isinstance(o,bytes) else canonical(o).encode())).hexdigest()
def request(payload,timeout=90):
    rec=read(F/'language_service.json')
    con=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);con.settimeout(timeout)
    with con:
        con.connect(rec['socket'])
        con.sendall((canonical(payload)+'\n').encode())
        with con.makefile('rb') as f:line=f.readline(2**21)
    if not line:raise ConnectionError('no complete response from registered service')
    return json.loads(line)
def render(payload):
    dat=canonical(dict(observation=payload['facts'],own_behavior_state=payload['state'],available_contracts=payload['contracts']))
    return '<|im_start|>system\n'+GUIDE+'<|im_end|>\n<|im_start|>user\n'+dat+'\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def serve():
    from llama_cpp import Llama,LlamaGrammar,llama_supports_gpu_offload
    profile=read('r9/provenance/offline_teacher.json');wp=Path(profile['path'])
    lock=(F/'locks/language_service').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert llama_supports_gpu_offload() and wp.stat().st_size==profile['bytes']
    assert sha(wp)==profile['sha256']
    model=Llama(model_path=str(wp),n_gpu_layers=-1,n_ctx=SAMPLING['n_ctx'],n_batch=SAMPLING['n_batch'],n_threads=2,seed=17,verbose=False)
    # Keep the socket path beneath Linux sun_path's 108-byte limit while the owner holds its scratch lock.
    work=Path(os.environ['TMPDIR']).resolve();addr=str(work.relative_to(Path.cwd())/'language.s')
    run_id=read(R/'RUN_CONTEXT.json')['run_id']
    safe=dict(run_id=run_id,host=socket.gethostname(),pid=os.getpid(),model=profile['model'],weight=profile['sha256'],
              weight_bytes=profile['bytes'],socket=addr,started=datetime.now(timezone.utc).isoformat(),
              sampling=SAMPLING,prompt_sha256=digest(GUIDE.encode()),sampling_sha256=digest(SAMPLING),
              implementation_sha256=sha(__file__),llama_cpp_version=importlib.metadata.version('llama-cpp-python'),
              rationale='No 7B or 8B checkpoint was present in the inventoried project/cache roots. Reused the validated R9 Qwen3-32B Q4_K_M checkpoint already on part4. No new weight download.')
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            start=time.monotonic();stamp=datetime.now(timezone.utc).isoformat()
            try:
                payload=json.loads(self.rfile.readline(2**20));op=payload.get('op')
                if op=='status':out=dict(ok=True,model=safe['model'],weight=safe['weight'],host=safe['host'])
                elif op=='close':
                    assert payload.get('run_id')==run_id;self.server.done=True;out=dict(ok=True)
                else:
                    assert op=='infer' and payload.get('contracts') and len(payload['contracts'])<=32
                    rendered=render(payload)
                    nt=len(model.tokenize(rendered.encode(),add_bos=True,special=True))
                    if nt+SAMPLING['max_tokens']>=SAMPLING['n_ctx']:raise ValueError('request exceeds the frozen token budget')
                    # Alternatives are whole grounded contracts; the model chooses a behavior and its conditions.
                    grammar='root ::= '+' | '.join(json.dumps(canonical(row),ensure_ascii=True) for row in payload['contracts'])
                    options=dict(grammar=LlamaGrammar.from_string(grammar,verbose=False),max_tokens=SAMPLING['max_tokens'],
                                 temperature=SAMPLING['temperature'],top_p=SAMPLING['top_p'],seed=SAMPLING['seed'])
                    decoded=model(rendered,**options)
                    raw=decoded['choices'][0]['text'];parsed=json.loads(raw)
                    assert parsed in payload['contracts']
                    out=dict(ok=True,raw=raw,parsed=parsed,usage=decoded['usage'],grammar=grammar,rendered_prompt=rendered,
                             weight=safe['weight'],model=safe['model'],service_host=safe['host'],cache_hit=False,
                             started_at_utc=stamp,elapsed_seconds=time.monotonic()-start,prompt_sha256=safe['prompt_sha256'],
                             sampling_sha256=safe['sampling_sha256'],cache_key_sha256=digest([payload,safe['weight'],safe['prompt_sha256'],safe['sampling_sha256']]))
            except Exception as e:
                out=dict(ok=False,error=type(e).__name__+': '+str(e),started_at_utc=stamp,elapsed_seconds=time.monotonic()-start)
            self.wfile.write(canonical(out).encode()+b'\n')
    class Server(socketserver.UnixStreamServer):
        request_queue_size=16
    with Server(addr,Handler) as server:
        os.chmod(addr,0o600);server.done=False
        put(F/'language_service.json',safe);print('READY',safe['model'],safe['weight'],flush=True)
        while not server.done:server.handle_request()
    Path(addr).unlink(missing_ok=True)
    model.close();put(F/'language_closed.json',dict(pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),run_id=run_id))
def launch():
    if (F/'language_service.json').exists():
        try:
            if request({'op':'status'},2)['ok']:print('Existing R31 language service is ready');return
        except OSError:pass
    log=F/('language_start_'+str(time.time_ns())+'.log')
    cmd=['.venv/bin/python','-B','scripts/run_checked.py','--label','R10_R31_language_service','--','.venv/bin/python','-B',__file__,'serve']
    with log.open('x') as f:
        p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    put(F/'language_launch.json',dict(wrapper_pid=p.pid,log=str(log),time=time.time(),command=cmd))
    print('language service wrapper PID',p.pid,'log',log)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='serve':serve()
    elif mode=='launch':launch()
    elif mode=='status':print(request({'op':'status'}))
    elif mode=='close':print(request({'op':'close','run_id':read(R/'RUN_CONTEXT.json')['run_id']}))
    else:raise ValueError(mode)
