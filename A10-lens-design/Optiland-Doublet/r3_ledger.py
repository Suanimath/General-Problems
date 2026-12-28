"""Audit conservation of cells, saved intervals and spectra, independently of screening.
Reconstruct the actual binary64 split endpoints from the initial data.
This checks bookkeeping. It cannot certify the implementation of the optical bounds.
"""
from pathlib import Path
import json,hashlib,numpy as np
from r3_glass import pupil,load,names,unique,G,Q
from r3_response import target
from r2_path import bracket


def read(name):return json.loads(Path('runs/'+name+'.json').read_text())
def get(name):return dict(np.load('runs/'+name+'.npz'))
def digest(name):return hashlib.sha256(Path('runs/'+name+'.npz').read_bytes()).hexdigest()
def paircode(p):return p[:,0].astype(np.int64)*len(unique)+p[:,1]
def numpairs(p):return len(np.unique(paircode(p)))
def pack(dat):
    p=dat['pairs'];b=dat['boxes']
    assert np.all((p>=0)&(p<len(unique))) and np.all(p[:,0]!=p[:,1])
    assert np.all(np.isfinite(b)) and np.all(b[:,0]<b[:,1])
    ids=paircode(p)
    j=np.lexsort((b[:,0],ids))
    a=ids[j];x=b[j]
    assert not np.any((a[1:]==a[:-1])&(x[1:,0]<x[:-1,1]))
    return a,x


def union(dat):
    a,x=pack(dat)
    change=(a[1:]!=a[:-1])|(x[1:,0]!=x[:-1,1])
    k,z=np.r_[True,change],np.r_[change,True]
    return a[k],np.column_stack((x[k,0],x[z,1]))


def checkcells(dest,source,depth):
    q,x=pack(dest)
    if not len(x):return
    if np.isscalar(source):
        l,h=np.full(len(x),source),np.ones(len(x))
    else:
        p,y=source
        # The previous intervals form a sorted, disjoint set, possibly with gaps.
        rec=lambda i,x:np.rec.fromarrays([i,x],names='pair,left')
        j=np.searchsorted(rec(p,y[:,0]),rec(q,x[:,0]),side='right')-1
        assert np.min(j)>=0 and np.array_equal(p[j],q)
        l,h=y[j,0],y[j,1]
    for _ in range(depth):
        z=(l+h)*.5
        assert np.all((z>l)&(z<h))
        left=x[:,0]<z
        l,h=np.where(left,l,z),np.where(left,z,h)
    assert np.array_equal(l,x[:,0]) and np.array_equal(h,x[:,1])


def case(key):
    tab=get('r3_'+key+'_inputs')
    _,_,A,F,f=target(Q(int(key=='projected')))
    nodes,_,angles=pupil()
    assert np.array_equal(tab['nodes'],nodes) and np.array_equal(tab['angles'],angles)
    assert np.array_equal(tab['unique'],unique) and np.array_equal(G[unique],tab['table'])
    assert len(np.unique(tab['table'],axis=0))==len(unique)==1501
    assert np.array_equal(unique[tab['ref']],load('r3focus')[1])
    assert np.array_equal(tab['f'],bracket(f).pair()) and Q(float(tab['minx']))<=2/(2+f)
    vv=[(Q(d)-1)/(Q(Fi)-Q(C)) for Fi,d,C in tab['table'][np.argsort(tab['ab'])]]
    assert all(a<b for a,b in zip(vv,vv[1:]))
    assert np.array_equal(np.sort(tab['ab']),np.arange(len(unique)))
    n=len(unique);total=n*(n-1)
    pre=None;records=[]
    for stage in ('full','axis','field','resolve','close'):
        keyfile='r3'+key+'_'+stage
        stat=read(keyfile);data=get(keyfile)
        ids=paircode(data['pairs'])
        rx=ids==int(paircode(tab['ref'][None])[0])
        nre=int(rx.sum())
        anchor=bool(np.any(rx&(data['boxes'][:,0]<=tab['ref_x'][0])&(data['boxes'][:,1]>=tab['ref_x'][1])))
        if key=='actual':assert anchor==(stage in ('full','axis'))
        if stage=='full':
            assert stat['unknown']==0 and stat['stride']==1 and len(data['unresolved'])==0
            assert stat['target']==key and stat['depth']==12
            # Flatten n by n row-major, then remove the diagonal.
            a,b=data['pairs'].T
            assert np.array_equal(data['ids'],ids-a-(b>a))
            root=float(tab['minx']);count=total
        else:
            root=pack(pre);count=len(pre['pairs'])
            if stage in ('axis','field'):
                assert count==stat['input'] and stat['materials']==numpairs(pre['pairs'])
                assert stat['threshold']==.00430065
            if stage=='resolve':
                root=union(pre);count=len(root[0])
                assert count==stat['components']
                assert np.array_equal(root[0],paircode(data['p']))
                assert np.array_equal(root[1].mean(axis=1),data['centre'])
                assert np.array_equal(data['p'][data['groups']],data['pairs'])
            if stage=='close':
                assert stat['original_intervals']==count
                assert np.array_equal(pre['p'][data['groups']],data['pairs'])
        rows=stat['log' if stage!='close' else 'details']
        start=count;visited=0;dropped=0
        for k,row in enumerate(rows):
            assert k==row[0];visited+=count
            if stage=='field':
                _,test,post,left,distinct=row
                assert test==count and 0<=left<=post<=test
                if k==0:
                    removed=records[-1]['anchor_pair_cells'] if key=='actual' else 0
                    assert post==test-removed
            else:
                if stage=='full':assert row[1]==count
                left,distinct,bins=row[-3:]
                assert sum(bins)==count and bins[0]==left and min(bins)>=0
            assert 0<=distinct<=left
            if k:assert distinct<=prev
            dropped+=count-left
            prev=distinct
            count=2*left
        assert left==len(data['pairs']) and numpairs(data['pairs'])==distinct
        assert 2*(dropped+left)==visited+start and (visited-start)%2==0
        checkcells(data,root,len(rows)-1)
        if stage in ('axis','field'):
            assert left==stat['retained'] and distinct==stat['remaining_pairs']
        if stage in ('resolve','close'):
            assert left==stat['left']
            expected=[[names[unique[k]]for k in p]for p in np.unique(data['pairs'],axis=0)]
            assert expected==stat['names']
        summary=dict(stage=stage,input=start,subdivisions=(visited-start)//2,
            tested=visited,output=left,pairs=distinct,anchor_pair_cells=nre,anchor_contained=anchor,
            excluded_or_deferred=dropped,sha256=digest(keyfile))
        records.append(summary)
        print(key,stage,len(ids),distinct,'ref',nre,anchor)
        pre=data
    if key=='actual':assert len(pre['pairs'])==0
    else:
        a,x=union(pre);assert len(a)==1
        u,v=divmod(int(a[0]),n);r=read('r3remaining')
        assert [names[unique[u]],names[unique[v]]]==r['pair']
        assert np.array_equal([float(Q(y)/(1-Q(y)))for y in x[0]],r['bracket'])
        count=1
        for bins in r['rounds']:
            assert sum(bins)==count and min(bins)>=0
            count=2*bins[0]
        assert count==r['unresolved']==0 and r['overlaps']==[]
    return dict(input_pairs=total,stages=records,other_pairs_unresolved=0)


def anchor():
    r=read('r3branch');d=get('r3branch')
    a=d['certified'];leaf=read('r3leaf')
    assert not len(d['unresolved']) and r['complete'] and r['certified']==len(a)
    assert np.min(a[:,2])==r['minimum_lower']>.00431
    assert np.all(a[:,0]<a[:,1]) and np.all(a[:-1,1]<=a[1:,0])
    cut,=np.flatnonzero(a[:-1,1]!=a[1:,0])
    assert np.array_equal([[a[0,0],a[cut,1]],[a[cut+1,0],a[-1,1]]],r['intervals'])
    assert -a[cut,1]==a[cut+1,0]==leaf['radius_mm']
    assert leaf['hessian'][0]>0 and leaf['worst_endpoint'][0]>.00431
    n=2;done=0
    for k,(j,seen,take)in enumerate(r['rounds']):
        assert j==k and seen==n and 0<=take<=n
        n=2*(n-take);done+=take
    assert n==0 and done==len(a)
    inp=get('r3branch_inputs');assert np.array_equal(inp['t3'],pupil()[0])
    assert np.array_equal(inp['ranges'],r['intervals'])
    return dict(parts=done,minimum_outer=r['minimum_lower'],inside_mm=leaf['radius_mm'],
                sha256=digest('r3branch'))


if __name__=='__main__':
    out={key:case(key)for key in ('actual','projected')}
    out['anchor']=anchor()
    Path('runs/r3ledger.json').write_text(json.dumps(out,indent=2)+'\n')
