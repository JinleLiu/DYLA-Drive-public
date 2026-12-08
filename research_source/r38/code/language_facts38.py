"""Make public map-distance comparisons explicit to both language branches."""
import ordinal36
from ordinal36 import prompts as original_prompts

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

def install(): ordinal36.prompts=prompts
