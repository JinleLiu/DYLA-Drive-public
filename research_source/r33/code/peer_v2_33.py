"""R33 peer v2: preserve a demonstrated task-entry option in the absence of an earlier conflict."""
from copy import deepcopy
from types import FunctionType
from peer_facts33 import compact,digest,event_facts,physical_key
from peer_pair33 import plan,presentations,consensus
from peer_decode33 import query
from peer_route33 import LocalTask


def augment(physical, transitions):
    out=dict(physical,candidates={},binding=deepcopy(physical["binding"]))
    for key,c in physical["candidates"].items():
        slot=physical["binding"][key]["slot"]
        entry=transitions[slot] if slot in transitions else transitions[str(slot)]
        row=dict(c,goal_entry=entry)
        out["candidates"][key]=row;out["binding"][key]["feature_sha256"]=digest(row)
    return out


def preserves_target(c):
    t=c["goal_entry"]
    return (t["goal_available"] and t["route_graph_complete"] and not t["current_goal_lane"]
            and (t["directed_successor_count"] or t["adjacent_goal_lane_sides"])
            and t["whole_body_measured_drivable"] and t["terminal_on_goal_directed_lane"]
            and t["continuous_terminal_goal_support_s"] is not None and t["continuous_terminal_goal_support_s"]>=1.)


def safe_interval(c):
    return (c["collision_pass"]==1 and c["drivable_pass"]==1 and c["clearance_1s_m"] is not None and c["clearance_1s_m"]>0.
            and (c["first_overlap_s"] is None or c["first_overlap_s"]>1.)
            and c["ttc_s"] is not None and c["ttc_s"]>=1.)


def resolve(physical,anchor_slot,different,protected=False):
    m=plan(physical,anchor_slot,different,protected)
    q=m["anchor"];n=m["numeric"];cs=m["candidates"]
    m["task_decision"]="original_numeric";m["pre_task_numeric"]=n
    if protected or m["requires_immediate_numeric"] or q not in m["eligible"]:
        return m
    # This is a preference for a previously feasible current-state anchor. A possibly legal lateral
    # transition is not licensed as a new replacement solely by observing the final lane.
    if q!=n and preserves_target(cs[q]) and not cs[n]["goal_entry"]["terminal_on_goal_directed_lane"] and safe_interval(cs[q]) and safe_interval(cs[n]):
        m.update(numeric=q,task_decision="retain_anchor_entering_supported_mission_corridor",pair=sorted((q,n)),event="goal_entry_tradeoff")
    elif q!=n and q not in m["pair"] and preserves_target(cs[q]) and different(q,n):
        m.update(pair=sorted((q,n)),event="goal_entry_tradeoff",task_decision="retain_task_compatible_anchor_in_pair")
    return m


def render_v2(menu,letters,order,task=True):
    """One compact, grouped contract. ID naming and output grammar remain independently reversible."""
    label=dict(zip(letters,"ABC"));binding={l:k for k,l in label.items()}
    s=menu["shared"]
    cars=[]
    for a in s["actors"]:
        row=dict(id=a["ref"],kind=a["kind"],position_xy_m=a["xy_m"],gap_m=a["gap_m"],route_ahead_m=a["route_ahead_m"],
                 velocity_xy_mps=a["reported_xy_mps"])
        if task:row["observed_motion"]=[a["same_track_speed_mps"],a["history_s"],a["frames"],a["speed_difference_mps"]]
        cars.append(row)
    view=dict(speed_mps=s["speed_mps"],stopped_s=s["stalled_s"],route_signal_red=s["red_protection"],past_wrongway_m=s["past_wrongway_m"],road_users=cars)
    if task:
        view.update(mission=s["task"],numeric_default_id=label.get(menu["numeric"]),anchor_candidate_id=label.get(menu["anchor"]))
    candidates=[]
    for k in order:
        c=menu["candidates"][k]
        row=dict(id=label[k],travel_1s_4s_m=[c["move1_m"],c["move4_m"]],speed_after_1s_mps=c["speed1_mps"],
                 endpoint_xy_m=c["end_relative_m"],continuous_ttc_s=c["ttc_s"],native_ttc_pass=c["pdm_ttc"],native_score=c["native_score"],
                 tracked_overlap_s=c["first_overlap_s"],overlap_actor=c["overlap_actor"],clearance_1s_4s_m=[c["clearance_1s_m"],c["clearance_4s_m"]],
                 comfort_pass=c["comfort_pass"],initial_jerk=c["early_jerk"],surface_collision_direction_pass=[c["drivable_pass"],c["collision_pass"],c["direction_pass"]],
                 direction_1s_4s_m=[c["direction_min1_m"],c["direction_min4_m"]],conflict_order=c["conflict_order"],first_cycle_timegap_s=c["first_cycle_timegap_s"])
        if task:
            row.update(verified_prefix=c["route_prefix"],mission_lane_entry=c["goal_entry"])
        candidates.append(row)
    return dict(view,candidates=candidates),binding


def language(menu,address,identity):
    if len(menu["pair"])!=2 or menu["requires_immediate_numeric"] or menu["event"]=="no_material_task_tradeoff":
        return menu["numeric"],menu["event"],[]
    calls=[]
    for n,(letters,order) in enumerate(presentations(menu["pair"])):
        obs,mapping=render_v2(menu,letters,order)
        calls.append(query(address,obs,mapping,identity,"goal_entry_pair_"+str(n)))
    choice,reason=consensus([row["physical"] for row in calls],menu["numeric"])
    return choice,reason,calls


def install_peer(sim,pl,out,arm,settings,spec):
    import peer_branch33
    from candidate32 import Candidate
    class TaskInspector(Candidate):
        def enhanced(self,vehicle,e,features,anchor):
            item,previews=super().enhanced(vehicle,e,features,anchor)
            tile=self.maps[item["map_sha256"]];any_mode=next(iter(previews))
            task=LocalTask(tile,previews[any_mode][0],item["rows"][any_mode]["geometry"]["rows"][0],self.map.maps)
            scores={};proofs={}
            for m,p in previews.items():
                scores[m],proofs[m]=task.inspect(p,item["rows"][m]["geometry"])
            item.update(peer_goal_entry=scores,peer_goal_evidence=proofs)
            return item,previews
    def enriched(item,tile):
        return augment(event_facts(item,tile),item["peer_goal_entry"])
    original=peer_branch33.install_peer
    # A private function namespace preserves all callbacks of the immutable v1 comparison and
    # of concurrent planners. Only the observer, numeric resolver and presentation are versioned.
    env=dict(original.__globals__,Candidate=TaskInspector,event_facts=enriched,plan=resolve,compare=language)
    function=FunctionType(original.__code__,env,original.__name__,original.__defaults__,original.__closure__)
    return function(sim,pl,out,arm,settings,spec)
