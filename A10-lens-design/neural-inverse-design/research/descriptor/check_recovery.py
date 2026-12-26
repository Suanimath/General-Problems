"""Compare a deliberately interrupted two-generation run with the CUDA control."""
from pathlib import Path
from argparse import ArgumentParser
from gpu_settlement import *
from base_dg import DATA

def compare(a,b,unbroken,rejoined):
    q=read(b/'settlement.json')
    require(q['disjoint'] and len(q['segments'])==1 and q['segments'][0]['stop']['reason']=='test','fixture interruption')
    x=read(a/'records.json')['records'];y=read(b/'records.json')['records']
    u,v=[read(t/'receipt.json')for t in (a,b)]
    require(len(x)==len(y)==4 and u['config']['mode']==v['config']['mode']=='pair' and
        u['config']['device']==v['config']['device'] and u['config']['options']==v['config']['options'],'matched settings')
    omit={'output_sha256','objective_eval_time_seconds','post_optimization_time_seconds',
           'total_runtime_seconds','algorithm_time_seconds'}
    changed=sorted(set(k for l,r in zip(x,y)for k in l if l[k]!=r[k]))
    require(set(changed)<=omit and all(set(l)==set(r)for l,r in zip(x,y)),'controller state')
    actions=['in_hash','proposals','n','grad','forward','gpu_counts','packets']
    for i in range(1,5):require(all(u['bills'][i][k]==v['bills'][i][k]for k in actions),'trajectory identity')
    records=[]
    for index in (1,3):
        blocks=[]
        for run in (unbroken,rejoined):
            fields=(io(run)/f'group_{index:05d}.bin').read_bytes().split(b'\n',2)
            require(fields[0]==b'LDG-CUDA-v1','batch tape')
            blocks.append(fields[-1])
        require(blocks[0]==blocks[1],'proposal digests, raw scores or packet checksums changed')
        records.append(hashlib.sha256(blocks[1]).hexdigest())
    require(amount(u['worker']['counts'])==amount(v['worker']['counts'])==Counter(q['all_calls']),'device ledger')
    save(b/'recovery.json',dict(test_interruption_at=q['segments'][0]['stop']['physical_packets'],
          fully_committed_groups=1,raw_batch_sha=records,changed=changed,strict_trajectory=True,
          actual=q['all_calls'],after_resume_transfers=q['final']['transfers'],
          after_resume_new=q['final']['current'],packets=q['all_packets'],source=digest(__file__)))
    print(q['all_calls'],changed)
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['a','b','unbroken','rejoined']:p.add_argument(k,type=Path)
    compare(**vars(p.parse_args()))

