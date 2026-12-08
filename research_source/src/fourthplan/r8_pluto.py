"""Project-private local connection to the locked native PLUTO environment."""
import json
import os
from multiprocessing.connection import Client
from pathlib import Path
from uuid import uuid4

class PlutoOption:
    def __init__(self,row,initialization):
        self.row=row;self.init=initialization;self.connection=None;self.session=None;self.last_profile={};self.endpoint='unused'
    def request(self,*args):
        if self.connection is None:
            override=os.environ.get('FOURTHPLAN_R8_PLUTO_INFO')
            info=Path(override or 'r8/resources/pluto_service.json')
            registry=Path('r8/resources/pluto_replicas_runtime.json')
            if not override and registry.is_file():
                pool=json.loads(registry.read_text())
                if pool['active']:
                    index=(os.getpid()+sum(self.row['token'].encode()))%len(pool['replicas'])
                    try:
                        marker=json.loads(Path(pool['replicas'][index]).read_text())
                        self.connection=Client(marker['address'],family='AF_UNIX')
                        self.endpoint='replica_'+str(index)
                    except (FileNotFoundError,ConnectionRefusedError):
                        # No session has begun. An already-started RPC session is never moved.
                        self.endpoint='primary_after_unavailable_replica'
            if self.connection is None:
                self.connection=Client(json.loads(info.read_text())['address'],family='AF_UNIX')
                if self.endpoint=='unused':self.endpoint='private' if override else 'primary'
        self.connection.send(args)
        ok,value=self.connection.recv()
        if not ok:
            if value['kind']=='native_empty':
                raise ValueError('native PLUTO empty candidate set')
            raise RuntimeError(value['error'])
        return value
    def begin(self):
        self.end()
        self.session=uuid4().hex
        self.request('begin',self.session,self.row['map'],self.row['type'],self.init.route_roadblock_ids,self.init.mission_goal)
    def trajectory(self,inp):
        self.last_profile={}
        reply=self.request('step',self.session,inp)
        if len(reply)==3:self.last_profile=reply[2]
        return reply[:2]
    def end(self):
        if self.session:
            self.request('end',self.session);self.session=None
    def close(self):
        self.end()
        if self.connection:
            self.connection.close();self.connection=None
