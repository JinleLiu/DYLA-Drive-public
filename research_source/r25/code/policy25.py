"""Use the frozen J1 and carry one route-light flag across high-level decisions."""
from policy24 import Policy
from release_policy import HighLevelMemory,select
from red25 import route_red

class Release(Policy):
    def __init__(self,out):
        super().__init__('J1',out)
        self.memory=HighLevelMemory()
        self.previous=None

    def decide(self,original,features,method):
        j1,gains=super().decide(original,features,method)
        e=self.now
        red=route_red(e)
        previous=self.previous
        if previous:assert e['clock']>previous['clock']
        mode,new=select(self.memory,protected=e['protected'],physically_distinct_group_count=len(e['groups']),route_red_now=red,native_mode=e['native'],frozen_j1_mode=j1)
        assert new.spent==self.spent
        e.update(policy='J1-Release',selected=mode,r25=dict(previous=previous,route_red_now=red,release=bool(e['r24']['first'] and self.memory.previous_route_red),j1=j1,spent=new.spent))
        self.previous=dict(k=e['k'],clock=e['clock'],red_ids=e['red'],route_red=red,pool_hash=e['pool_hash'])
        self.memory=new
        return mode,gains

