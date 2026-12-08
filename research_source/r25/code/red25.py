"""Route-specific red protection from the original pool's named field."""
from fourthplan.r8_schema import NAMES
INDEX=NAMES.index('red_ahead')
assert INDEX==26
def route_red(e):
    values={e['native_components'].get(m,e['native_components'].get(str(m)))[INDEX] for m in e['modes']}
    assert len(values)==1 and values<={0.,1.}
    affects=bool(e['red']) and bool(next(iter(values)))
    assert not affects or e['protected']
    return affects

