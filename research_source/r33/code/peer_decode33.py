"""Bounded, synchronous calls to the registered private model. Never infer a missing reply."""
import json
import socket
import time
from peer_facts33 import digest
from peer_pair33 import presentations,render,consensus

def query(address, observation, mapping, identity, label, fmt="id", timeout=120):
    request=dict(op="infer",format=fmt,observation=observation)
    expected="root ::= "+" | ".join(json.dumps(k) for k in sorted(mapping))
    raw={}; error=None; physical=None;start=time.monotonic();epoch=time.time()
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
            client.settimeout(timeout);client.connect(str(address))
            client.sendall((json.dumps(request,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n").encode())
            with client.makefile("rb") as f:line=f.readline(2**21)
        if not line.endswith(b"\n"):
            raise ValueError("incomplete decoder response")
        raw=json.loads(line)
        if not raw.get("ok") or not raw.get("valid"):
            raise ValueError(raw.get("error","invalid answer"))
        if not (raw["run_id"]==identity["run_id"] and raw["weight"]==identity["weight"]
                and raw["template_sha256"]==identity["template_sha256"] and raw["decoder_sha256"]==identity["code"]):
            raise ValueError("model, template, code or run identity mismatch")
        if fmt=="id" and raw["grammar"]!=expected:
            raise ValueError("different constrained grammar")
        if raw["cache_hit"] is not False or not raw["input_tokens"] or raw["usage"]["prompt_tokens"]!=len(raw["input_tokens"]):
            raise ValueError("missing evidence of genuine token evaluation")
        physical=mapping[raw["parsed"]]
    except (KeyError,ValueError,OSError,TimeoutError) as exc:
        error=type(exc).__name__+": "+str(exc)
    return dict(label=label,request=request,request_digest=digest(request),response=raw,letter_to_physical=mapping,
                display_rank=[mapping[c["id"]] for c in observation["candidates"]],physical=physical,
                error=error,unix_epoch=epoch,wall_s=time.monotonic()-start)


def compare(menu,address,identity):
    keys=menu["pair"]
    if len(keys)!=2 or menu["requires_immediate_numeric"] or menu["event"]=="no_material_task_tradeoff":
        return menu["numeric"],menu["event"],[]
    calls=[]
    for n,(letters,order) in enumerate(presentations(keys)):
        view,mapping=render(menu,letters,order)
        calls.append(query(address,view,mapping,identity,"paired_"+str(n)))
    key,why=consensus([c["physical"] for c in calls],menu["numeric"])
    return key,why,calls
