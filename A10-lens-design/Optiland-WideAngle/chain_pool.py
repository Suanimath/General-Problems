"""Profiled pair exchanges at three independent solutions, with frozen controls.

Step size is in the 33-dimensional optical parametrization. The prediction
and the penalty below are used only to prioritize a bounded nonlinear fit.
"""
from model import *
import csv


def collect(target, parents, max_per_parent=173):
    rows=[];choices=[];seen=set();controls=[]
    for src in parents:
        root='abs_'+src
        pool=np.load('models/'+root+'_starts.npz')
        data=[r for r in csv.DictReader(open('runs/'+root+'_pairs.csv')) if r['row']!='']
        assert len(data)+1==len(pool['I'])
        def candidate(k):
            idx=pool['I'][k]
            return tuple(int(i) for i in idx),pool['z'][k]
        def entry(k):
            q=data[k]
            assert int(q['row'])==k
            return (float(q['estimate']),float(q['max_step']),int(q['left']),int(q['right']))
        controls.append((src,len(data),*candidate(-1)))
        for j in range(len(data)):
            est,step,lo,hi=entry(j)
            ids,z=candidate(j)
            choices.append((src,j,ids,z,est,step,lo,hi))
    for _,_,idx,_ in controls:seen.add(idx)
    def take(s,budget):
        n=0
        for r in s:
            if r[2] in seen:continue
            rows.append(r);seen.add(r[2]);n+=1
            if n>=budget:return
    # First take the best trust-penalized move per element pair.
    for src in parents:
        local=[o for o in choices if o[0]==src]
        merit=lambda r:r[4]+3.5e-6*r[5]**2
        for lo in range(1,9):
            for hi in range(lo+1,9):
                take(sorted([r for r in local if (r[6],r[7])==(lo,hi)],key=merit),1)
    for src in parents:
        local=[o for o in choices if o[0]==src]
        take(sorted([r for r in local if r[5]<1.8],key=lambda r:r[4]),max_per_parent//3)
        used=sum(r[0]==src for r in rows)
        if used<max_per_parent:take(sorted(local,key=merit),max_per_parent-used)
    for c in controls:rows.append((*c,0.,0.,0,0))
    with open('runs/'+target+'_seed.csv','w',newline='')as f:
        w=csv.writer(f)
        w.writerow(['index','source','row','estimate','peak_step','left','right','materials'])
        for k,(src,j,idx,z,est,step,lo,hi) in enumerate(rows):
            w.writerow([k,src,j,est,step,lo,hi,' + '.join(names[j]for j in idx)])
    np.savez('models/'+target+'_seed.npz',I=np.array([r[2]for r in rows]),z=np.stack([r[3]for r in rows]))
    print('offered',len(choices),'unique',len(set(r[2]for r in choices)),'selected with controls',len(rows),
          'controls',[(j,rows[j][0])for j in range(len(rows)-len(parents),len(rows))])


if __name__=='__main__':
    collect(sys.argv[1],sys.argv[2:])
