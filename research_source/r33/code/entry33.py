"""Public lane-entry evidence on the shared 100 ms tracker. No new trajectory generation."""
from peer_facts33 import physical_key, supported_prefix
from peer_route33 import LocalTask
from peer_v2_33 import augment, resolve
from geometry32 import integrate

def compare_entry(owner,item,tile,previews,physical,anchor,different,protected):
    signals={}
    for slot,path in previews.items():
        geom=integrate(owner.projector,owner.projector.trace(path,item["vehicle"]))
        candidate=physical["candidates"][physical_key(slot)]
        assert candidate["route_prefix"]==supported_prefix(geom)
        task=LocalTask(tile,path[0],geom["rows"][0],owner.map.maps)
        summary,_=task.inspect(path,geom)
        signals[slot]=summary
    enriched=augment(physical,signals)
    return enriched,resolve(enriched,anchor,different,protected)
