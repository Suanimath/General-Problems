"""Freeze the scope before any separate research tracks are combined."""
from pathlib import Path
import csv,json,zipfile
from functools import lru_cache

def named_reports():
    old=[r['name']for r in csv.DictReader(Path('runs/eligible.csv').open())]
    assert len(old)==13 and 'plane'in old
    files=[Path("models")/(tag+".report.json")for tag in old]
    files+=list(Path('models').glob("r2*.report.json"))
    return sorted(files)

@lru_cache(None)
def previous():return json.loads(Path("runs/r2_firstfiles.json").read_text())

def covered(path):
    if path.name.startswith(('r2','independent_r2','mtf_r2')):return True
    if path.name in ('SECOND.md','R2_RUN.md'):return True
    return path.as_posix()in previous()

if __name__=="__main__":
    with zipfile.ZipFile('Optiland-Doublet.zip')as z:
        source=z.read('Optiland-Doublet/SHA256SUMS').decode().splitlines()
    old={name:digest for digest,name in (row.split('  ',1)for row in source)}
    print("original files",len(old),"combined reports",len(named_reports()))
    Path('runs/r2_firstfiles.json').write_text(json.dumps(old,indent=2)+'\n')
