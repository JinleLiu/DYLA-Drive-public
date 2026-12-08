"""Small command-line interfaces for the reproducible components."""
import argparse
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(prog='dyla-drive')
    sub=parser.add_subparsers(dest='mode', required=True)
    for name in ('prompt', 'bind'):
        p=sub.add_parser(name); p.add_argument('packet', type=Path)
        if name=='bind':
            p.add_argument('--base',required=True);p.add_argument('--adapter',required=True)
    sub.add_parser('speed-example')
    args=parser.parse_args()
    if args.mode=='speed-example':
        import numpy as np
        from .arrival import FROZEN,plan_speed
        t=np.linspace(0.,4.,41); arc=8*t
        distance,speed,accel=plan_speed(t,arc,np.full_like(t,8.),arc,7.,0.,9.,17.,FROZEN,None,True)
        result={'source':'synthetic interface example','time_s':t.tolist(),'distance_m':distance.tolist(),
                'speed_mps':speed.tolist(),'acceleration_mps2':accel.tolist()}
    else:
        from .grounding import validate,prompts,bind
        packet=validate(json.loads(args.packet.read_text()))
        if args.mode=='prompt':
            messages,targets=prompts(packet)
            result={'messages':messages,'target_order':[t['handle'] for t in targets]}
        else:result=bind(packet,args.base,args.adapter)
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
