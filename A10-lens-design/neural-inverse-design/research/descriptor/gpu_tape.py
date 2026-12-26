"""Read-only, score-blind checks of completed append-only CUDA ledgers."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import hashlib,json,struct
from base_dg import read,save,require
from gpu_ldg import hashfile

def verify_tape(file,stamp,launch):
    identifier=hashfile(launch)
    require(stamp['id']==identifier,'cohort launcher')
    ident=b'LDG-CUDA-v1\n'+identifier.encode('ascii')+b'\n'
    full=hashlib.sha256()
    inputs=hashlib.sha256()
    shapes=Counter()
    values=0
    with open(file,'rb')as data:
        header=data.read(len(ident))
        require(header==ident,'wrong tape')
        full.update(header)
        while True:
            word=data.read(4)
            if not word:break
            require(len(word)==4,'incomplete size')
            n=struct.unpack('<I',word)[0]
            require(1<=n<=300,'invalid cohort size')
            raw=data.read(64+8*n)
            require(len(raw)==64+8*n,'incomplete values')
            require(hashlib.sha256(word+raw[:-32]).digest()==raw[-32:],'batch integrity')
            full.update(word)
            full.update(raw)
            inputs.update(word+raw[:32])
            shapes[str(n)]+=1
            values+=n
    p=stamp['progress']
    require(full.hexdigest()==stamp['tape_hash'],'ledger digest')
    require(shapes==p['shapes'] and values==p['batch_values']==p['new']+p['reused'],'shape or count')
    require(stamp['actual']['search_vmap']==p['new'],'device calls')
    return dict(first=stamp['indices'][0],last=stamp['indices'][-1],values=values,counts=shapes,packets=sum(shapes.values()),
             inputs=inputs.hexdigest(),file=full.hexdigest(),fresh=p['new'],reused=p['reused'])

def check(src,dest=None,require_full=False):
    launch=read(src/'launch.json')
    require(launch['dispatch']=='cohort','cohort only')
    logs=sorted(src.rglob('group_*.done.json'))
    entries=[]
    for path in logs:
        key=path.name.split('.')[0]
        rec=read(path)
        offset=entries[-1]['last']if entries else 0
        require(rec['indices']==list(range(offset+1,offset+1+len(rec['indices']))),'ordinal')
        entries.append(verify_tape(path.with_name(key+'.bin'),rec,launch))
    if require_full:
        final=read(src/'finished.json')
        require(final['complete'] and hashfile(launch)==final['id'] and
              len(entries)==len(list(src.rglob('group_*.bin'))),'unfinished ledger')
        expected=read(src/'gpu.json')['counts']['search_vmap']
        require(sum(v['fresh'] for v in entries)==expected['designs'] and
            sum(v['packets']for v in entries)==expected['packets'] and not any(v['reused'] for v in entries),'unsettled replay')
    n=sum(r['values']for r in entries)
    print('verified',len(entries),'generation(s)',n,'in',sum(r['packets']for r in entries),'CUDA batches')
    if dest:save(dest,dict(id=hashfile(launch),groups=entries,total=n,complete_verified=require_full))
    return entries

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('src',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--complete',action='store_true')
    q=ap.parse_args()
    check(q.src,q.output,q.complete)

