"""Cross-check per-PID CUDA counts, cooperative stops and committed value tapes.
Host only. No optical values inspected to select designs during settlement.
"""
from gpu_journal import *
from contextlib import nullcontext

def units(rows):
    return Counter({k:v['packets']for k,v in rows.items()})

def verify_pays(src,stamp,launch,parents,final):
    k=stamp['index']
    require(stamp['launch']==launch,'experiment identity')
    proof_file=proof(src,k)
    require(stamp['proof']==digest(proof_file),'dispatch log digest')
    work=io(src)
    fl=stamp['files']
    require(set(fl)==set(ident_files(k,stamp['jobs'])) and
        all(digest(work/f)==v for f,v in fl.items()),'immutable committed group')
    actual=Counter()
    packets=Counter()
    ranks={u['stop']['pid']:j for j,u in enumerate(parents)}
    ranks[final]=len(ranks)
    require(len(ranks)==len(parents)+1,'unique process IDs')
    last=-1
    stream=(work/f'group_{k:05d}.bin').open('rb') if k else nullcontext(None)
    with stream as values,proof_file.open() as items:
        if k:
            require(values.readline()==b'LDG-CUDA-v1\n' and values.readline().strip()==read(
                    work/f'group_{k:05d}.done.json')['id'].encode('ascii'),'tape header')
        for raw in items:
            pid,tag,n,s,y,value=json.loads(raw)
            require(pid in ranks and ranks[pid]>=last and len(bytes.fromhex(s))==32,'physical dispatch order')
            last=ranks[pid]
            if tag=='search_vmap':
                word=values.read(4)
                require(value is None and int.from_bytes(word,'little')==n and 1<=n<=300,'paid batch')
                block=values.read(32+8*n)
                require(hashlib.sha256(word+block).digest()==values.read(32),'batch checksum')
                payload=block[32:]
            else:
                require(n==1 and value is not None,'scalar accounting')
                payload=np.asarray(value,dtype='<f8').tobytes()
            require(hashlib.sha256(payload).hexdigest()==y,'paid result')
            actual[(pid,tag)]+=n
            packets[(pid,tag)]+=1
        require(not k or not values.read(1),'extra values')
    require(sum(packets.values())==stamp['packets'] and
            sorted([[a,b,c]for (a,b),c in actual.items()])==sorted(stamp['issued_by']),'physical group')
    return actual,packets

def settle(src,rs,rc,launch):
    src=root(src)
    require(launch.get('journal')==1 and not (src/'segments.json').exists(),'journal scheme')
    record=read(src/'journal.json')
    start=read(src/'journal_begin.json')
    require(digest(src/'launch.json')==record['launch']==start['launch'] and
            digest(src/'journal_begin.json')==record['parent_hash'] and
            record['pid']==rc['pid']==start['pid']==rs['used']['pid'] and start['device']==launch['device'],
            'final process')
    earlier=start['parents']
    pause=[]
    previous=[]
    for q in earlier:
        old=src.parent/q['group']
        require(old.parent==src.parent and q['group']!=src.name and q==parent_info(old,launch) and
                read(old/'journal_begin.json')['parents']==previous,'complete process lineage')
        previous.append(q)
        if launch['mode']!='pair':require(q['stop']['reason']=='supervisor','no test stops in study')
        cur=q['stop']['current']
        if cur:require(digest(rolling(old,cur['index']))==cur['sha'],'interrupted paid sequence')
        pause+=q['used']['cooling_periods']
    current=record['pid']
    require(record['commits']=={p.name:digest(p)for p in sorted(src.glob('commit_*.json'))},'committed group identities')
    counter=Counter();packets=Counter()
    total=Counter();packet_count=Counter()
    summaries=[]
    expected=0
    for f in sorted(record['commits']):
        row=read(src/f)
        require(row['index']==expected,'generation order')
        expected+=row['jobs']
        vals,counts=verify_pays(src,row,record['launch'],earlier,current)
        counter.update(vals);packets.update(counts)
        for (pid,k),v in vals.items():total[k]+=v
        for (pid,k),v in counts.items():packet_count[k]+=v
        require(total==amount(row['cumulative']) and packet_count==units(row['cumulative']),'generation totals')
        summaries.append({k:row[k]for k in ('index','jobs','packets','proof','issued_by','restored','transfers')})
    require(total==Counter(record['combined'])==amount(rc['counts']) and
         packet_count==units(rc['counts']),'logical totals match disjoint CUDA evaluations')
    for row in [p['stop']for p in earlier]+[dict(pid=current,issued=record['current'],physical_packets=record['physical_packets'])]:
        own=Counter({k:v for (pid,k),v in counter.items()if pid==row['pid']})
        tasks=sum(v for (pid,k),v in packets.items()if pid==row['pid'])
        require(own==Counter(row['issued']) and tasks==row['physical_packets'],'unpaid duplicate or missing dispatch')
    if earlier:
        rs['last_process_only']=dict(rs['used'])
        rs['used']=dict(rs['used'],cooling_periods=pause+rs['used']['cooling_periods'])
        rs['accounting_note']='Usage fields except interval list describe the last segment only. All physical segments in settlement. Replayed work does not increase the continuation ceiling.'
    return dict(digest=digest(src/'journal.json'),segments=earlier,final=record,groups=summaries,all_calls=total,
        all_packets=packet_count,interrupted=bool(earlier),disjoint=True,transfers_are_new_evaluations=False)

