"""Retry the unchanged official JSON after the resource guard interrupted a job."""
from x4glue import evaluate_design,Path,json,sys,time
import hashlib

def retry(key):
    assert key.startswith('x4')
    src=Path('models/'+key+'.optiland.json')
    dst=Path('models/'+key+'.report.json')
    assert src.is_file() and not dst.exists()
    payload=src.read_bytes();signature=hashlib.sha256(payload).hexdigest()
    start=time.monotonic()
    print('checking',key,signature,flush=True)
    report=evaluate_design(json.loads(payload),challenge='wide_angle')
    assert src.read_bytes()==payload and not dst.exists()
    dst.write_text(json.dumps(report,indent=2))
    print(key,report['status'],report['score'],report['official'],round(time.monotonic()-start,2),str(report['violations'])[:640],flush=True)
    assert report['official']and report['eligible']

if __name__=='__main__':
    for key in sys.argv[1:]:retry(key)

