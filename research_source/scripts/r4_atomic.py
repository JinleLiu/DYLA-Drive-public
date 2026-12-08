"""Place the short-lived publication file under the active registered run scratch."""
import json,os,tempfile
from pathlib import Path
def write_json(path,obj,**kwargs):
    path=Path(path);scratch=Path(os.environ['TMPDIR'])
    if scratch.parent!=Path(__file__).resolve().parents[1]/'.scratch' or not (scratch/'lock').is_file():
        raise RuntimeError('use scripts/run_checked.py for this stage')
    with tempfile.NamedTemporaryFile('w',dir=scratch,delete=False,encoding='utf-8') as stage:
        json.dump(obj,stage,**kwargs)
    os.replace(stage.name,path)

