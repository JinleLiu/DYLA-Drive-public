"""Map distinct deployed implementations to their immutable identities and job registrations."""
from pathlib import Path
import json
H='Recovery-HistoryInit'
R=Path('r29')
G=R/'registration'
REV=R/'revisions/history_init/registration'
def read(p):return json.loads(Path(p).read_bytes())
def freeze_for(method):
    return (REV if method==H else G)/'v1.json'
def possible():
    jobs=list(read(G/'v1.json')['possible'])
    if (REV/'v1.json').is_file():jobs+=read(REV/'v1.json')['possible']
    return jobs
def registered_h():
    return (REV/'v1.json').is_file()
