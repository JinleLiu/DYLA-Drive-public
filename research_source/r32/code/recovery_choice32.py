"""One candidate-evaluation gate for observed persistent stalls after the common Q32 decision."""
from pathlib import Path
import time
import socket
import numpy as np
import torch
from candidate32_release import ConfirmedRelease, NUM31, numeric_audit
from choices32 import build,reasons
from clearance_feedback32 import evidence
from decoder32 import request,WEIGHT
from observable31 import current_packet,hash_object
from paths32 import read
from candidate32 import NUM,LANG

class RecoveryChoice(ConfirmedRelease):
    def __init__(self,audit,out,settings,arm):
        super().__init__(audit,out,settings,'R32-Q')
        self.preference=arm
        self.tried_in_stall=False
    def event(self,pl,e,features,original):
        # Evaluate the immutable Q32 exactly once with its ordinary autonomous trigger.
        q=super().event(pl,e,features,original)
        item=self.events[-1]
        rec=e['r29'];p=self.settings['recovery'];past=rec['high_interval_mps']
        if rec['speed']>=p['exit_speed_mps'] or (len(past)==p['window_high_intervals'] and min(past)>p['entry_max_high_mean_speed_mps']):
            self.tried_in_stall=False
        ready=(not self.tried_in_stall and rec['normal'] and not rec['wait']['objects'] and not item['protected']
               and len(past)==p['window_high_intervals'] and max(past)<=p['entry_max_high_mean_speed_mps']
               and rec['speed']<=p['entry_instant_speed_mps'] and not e['r26']['joint'])
        if not ready or 'rows' not in item:return q
        ref=item['rows'][q]['geometry']['goal_forward_m']
        if ref is None or ref>=p['min_forward_gain_m']:return q
        packet=current_packet(pl.r9_input);vehicle=pl.r9_input.history.current_state[0].car_footprint.vehicle_parameters
        previews={m:np.asarray(pl.r9_preview[j])[:41] for j,m in enumerate(e['modes'])}
        vetoed=item.get('crossing_release',{}).get('blocked',{})
        masked={};diagnostic={}
        for m,row in item['rows'].items():
            masked[m]=dict(row);facts=row['facts'];why=[];envelope=None
            if m!=q:
                why=reasons(facts,row['geometry'])
                if not row['eligible']:why.append('native_admission')
                if facts is not None:
                    gain=facts['goal_forward_m']
                    if facts['corridor']!='verified_forward' or facts['verified_body'] is not True:why.append('unverified_legal_body_or_direction')
                    if gain is None or gain-ref<p['min_forward_gain_m']:why.append('no_verified_progress_gain')
                    if facts['direction_pass']<1. or facts['pdm_ttc']<1.:why.append('preview_direction_or_TTC')
                    if row['early_timegap']<p['min_early_headway_s']:why.append('early_headway')
                    if vetoed.get(m):why.append('observed_crossing_not_cleared')
                if not why:
                    envelope=evidence(previews[m],packet,vehicle,p['min_object_clearance_m'])
                    if not envelope['passes']:why.append('tight_clearance_not_supported_by_observed_motion')
                if why:masked[m]['eligible']=False
            diagnostic[m]=dict(reasons=why,envelope=envelope)
        obs,mapping,numeric,scores,gates,deltas=build(dict(item,rows=masked),previews,q)
        if len(mapping)>1:
            self.tried_in_stall=True
            # The two evaluators receive the same grounded evidence; no identity is exposed.
            for c in obs['candidates']:
                proof=diagnostic[mapping[c['id']]]['envelope']
                values=[dict(type=d['type'],first_cycle_min_m=round(d['first_cycle_min_m'],4),
                    observed_max_corner_error_m=round(d['max_corner_residual_m'],4),observed_max_horizon_s=round(d['observed_max_horizon_s'],4)) for d in (proof or {}).get('narrow',{}).values()]
                c['close_stationary_road_users']=values
        item.update(sample_role='confirmed_stall',feedback_clearance=diagnostic,observation_packet=obs,packet_sha256=hash_object(obs),
                    id_to_slot=mapping,numeric=numeric,numerical_terms=scores,gates=gates,first_cycle_deltas=deltas,alternative_available=len(mapping)>1)
        sel=q
        if len(mapping)>1 and self.preference==NUM:sel=mapping[numeric]
        elif len(mapping)>1 and self.preference==LANG:
            request_data=dict(op='infer',format='id',observation=obs);start=time.time();response={};valid=False;reason=None
            try:
                response=request(request_data);valid=(response.get('ok') and response.get('valid') and response.get('weight')==WEIGHT and response.get('parsed') in mapping)
                if not valid:raise ValueError(response.get('error','invalid constrained reply'))
                sel=mapping[response['parsed']]
            except (OSError,TimeoutError,ValueError,KeyError) as ex:reason=str(ex)
            self.calls.append(dict(k=int(e['k']),clock=int(e['clock']),frozen_Q=self.settings['Q_sha256'],simulation_host=socket.gethostname(),
                started_epoch=start,elapsed_s=time.time()-start,packet_sha256=item['packet_sha256'],request=request_data,response=response,
                valid=bool(valid),id_to_slot=mapping,selected=sel,fallback=reason))
        item['selected']=sel
        return sel
    def configure(self,spec):
        self.branch=None
        if spec and not spec.get('recovery_only'):raise ValueError('recovery-only deployment does not accept forced windows')

def make_audit(arm,out,settings):
    assert arm in ('R32-Q',NUM,LANG)
    cfg=read(settings);torch.manual_seed(cfg['planner_torch_seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg['planner_torch_seed'])
    audit=numeric_audit(NUM31,out,settings);view=RecoveryChoice(audit,out,cfg,arm)
    old_attach=audit.attach;old_finish=audit.finish;old_config=getattr(audit,'configure_run',None)
    def attach(pl):
        audit.attach=old_attach;view.attach(pl)
    def finish():old_finish();view.save()
    def configure(options):
        if old_config:old_config(None)
        view.configure(options)
    audit.attach=attach;audit.finish=finish;audit.configure_run=configure
    return audit
def install_frozen(simulation,planner,out,method,selection):
    from r9_student import install
    from policy30 import bind_edges
    audit=make_audit(method,out,selection)
    audit.bind_controller(simulation);install(planner,'DirectRule');audit.attach(planner);bind_edges(audit,planner,out)
    return audit
