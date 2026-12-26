"""Log every ordinary Python open under data/ in the training process.
The hashable glass file contains no design and the allowed quadratures no scores.
This is reproducibility instrumentation, not a security boundary.
"""
import os,sys
from base_dg import ROOT,DATA,read,save,require,metadata
from collections import Counter

def make_catalog():
    f=DATA/'LD01m/catalog.json'
    t=metadata()
    table={k:t[k]for k in ('indices','names')}
    if f.exists():require(table==read(f),'changed catalogue')
    else:save(f,table)
def watch(source,output,gpu=False):
    os.environ['DG_CATALOG_ONLY']='1'
    allowed={str(source/'first.json'),str(source/'limits.json'),str(DATA/'LD01m/catalog.json')}
    if gpu:allowed.add(str(source/'gpu_origin.json'))
    for k in (4,5,7):allowed.add(str(DATA/f'DG08/order_{k}.json'))
    access=Counter()
    parent=str(DATA)+os.sep
    own=str(output)+os.sep
    def log(event,args):
        if event!='open' or isinstance(args[0],int):return
        path=os.path.abspath(os.fsdecode(args[0]))
        if not path.startswith(parent) or (path.startswith(own) and path not in allowed):return
        if path not in allowed:raise RuntimeError('unexpected search data '+os.path.relpath(path,DATA))
        access[os.path.relpath(path,DATA)]+=1
    sys.addaudithook(log)
    return access
if __name__=='__main__':make_catalog()

