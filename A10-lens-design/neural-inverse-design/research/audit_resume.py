"""Run with paths to uninterrupted and interrupted output folders."""
import sys,json
from pathlib import Path
from pupil import base
from verify import pack,audit
out=Path(__file__).parent/'results/R02'
out.mkdir(exist_ok=True)
def read(path,name):
    data=pack(Path(path))
    (out/(name+'.json')).write_text(json.dumps(data,allow_nan=False))
    for r in data['history']:
        del r['seconds']
    del data['seconds']
    return data
a,b=read(sys.argv[1],'continuous'),read(sys.argv[2],'resumed')
assert a==b
print('history, event types and pool identical')
