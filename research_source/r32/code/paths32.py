"""Persistent state owned by the single R32 clock."""
from pathlib import Path
from paths31 import read, put, sha, immutable, CODEPATH as PARENT_PATH
R = Path('r32')
F = R / 'resources'
G = R / 'registration'
CODEPATH = 'r32/code:' + PARENT_PATH
START = R / 'start/DYLA_R32_START_20261202'
