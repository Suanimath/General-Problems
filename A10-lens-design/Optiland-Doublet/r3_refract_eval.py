"""Verify optical budgets and the two failed-proposal resets independently."""
import sys,json
import numpy as np
import r3_refract as slope
import r3_aircontact as air
import r3_balance as ab
import r3_neighbor_eval as ev
from base import G,load
from r3_obliquity import inspect
from pathlib import Path

def predict(z,g,mode):
    x=z.astype(np.longdouble)
    p=g.astype(np.longdouble)
    first,second=p.transpose(1,2,0)
    n,m=first[1],second[1]
    high=first.max(0);low=first.min(0)
    F=x[:,8]+100;gap=10*x[:,4]
    c=x[:,0]/100;d=x[:,1]/100;u=x[:,2]/100;t=10*x[:,3]
    if mode=='air':
        va=(n-1)/(first[0]-first[2]);vb=(m-1)/(second[0]-second[2])
        assert np.all(vb>va)
        t=np.minimum(t,n*F)
        c=np.minimum(c,n*(1-np.sqrt(60/F))/(t*(n-1)))
        A=1.-c*t*(n-1)/n
        power=va/(va-vb)/F
        d=(c-power/(n-1))/A
        x[:,0]=100*c;x[:,3]=t/10;x[:,5]=np.minimum(x[:,5],m*(A*F-60)/10);x[:,6]=0
    sine=np.longdouble('.052336');Q=np.longdouble('6.25')/(1-np.longdouble('.052408'))
    h=Q*np.abs(c)
    assert np.all(h<1) and np.all(low>1)
    center=np.sqrt(1-h*h)
    j=np.sqrt(1-sine*sine)*center-sine*h
    assert np.min(j)>0
    U=sine+h*(np.sqrt(high*high-1+j*j)-j)
    assert np.all(U<.999999)
    P=Q+(t+Q*h/(1+center))*U/np.sqrt(low*low-U*U)
    lim=(np.longdouble('.999999')-U)/(high*P)
    r=np.clip(d,-lim,lim)
    if mode=='air':
        f=r
        assert np.all(r*A>c-1.e-12)
    else:
        A=1-c*t*(n-1)/n
        before=(n-1)*(A*d-c);after=(n-1)*(A*r-c)
        f=u+(after-before)*A/((A+gap*after)*(A+gap*before)*(m-1))
    x[:,1]=r*100;x[:,2]=f*100
    assert np.max(U+high*P*np.abs(r))<1.
    return np.array(x,dtype=float)

def audit(name='r3refract',start='0',end='24'):
    project=air if name=='r3air'else slope
    assert name in ('r3air','r3refract')
    p=project.plan(name)
    for row in p['rows'][int(start):int(end)]:
        key=row['key'];head=name+'5_'+key;dest=name+'_audit_'+key
        q=ab.get(head);old='r3balance5_'+key
        control=ab.get(old)
        newfile=ab.path(head).with_suffix('.npz');oldfile=ab.path(old).with_suffix('.npz')
        assert q['plan']==ab.h(ab.path(name+'_plan')) and q['file']==ab.h(newfile)
        assert q['control']==control['file']==ab.h(oldfile)
        assert q['device']==control['device'] and q['limits']==control['limits']and q['parts']==control['parts']
        assert q['trials']==control['trials']==p['roots'] and sum(q['parts'])==p['rays']
        origin=ab.get('r3balance_audit_'+key)['items'][5]
        if ab.path(dest).exists():
            cached=ab.get(dest)
            assert cached['file']==q['file'] and cached['previous']==origin['winner']['score']
            print('reuse',key);continue
        cat,sets=ev.path(key[-3:],row['seed'])
        with np.load(oldfile)as initial,np.load(newfile)as values:
            for t in ('value','index','number','param','length'):
                assert np.array_equal(initial[t],values[t])
            marks=values['refract'];mask=marks[:,1]>0
            assert mask.sum()==q['altered']and np.all(marks[mask,0]==1.e21)
            assert np.all(initial['loss0'][mask]==1.e21)
            assert np.array_equal(initial['loss0'][~mask],values['loss0'][~mask])
            restored=mask&(values['loss0']<1.e15)
            assert restored.sum()==q['returned']
            pairs=cat[initial['index'][mask]];z=initial['value'][mask,:9]
            x=predict(z,G[pairs],'air'if name=='r3air'else'slope')
            err=float(np.max(np.abs(marks[mask,2:]-x[:,1:3])/(1.+np.abs(x[:,1:3]))))
            assert err<1.e-11,err
            win=values['kept2'][values['sel'][0]]
            diagnostic=[]
            if key==p['design_case']:
                raw=np.load('runs/r3_pupil.npz')['nodes'][:,:2]
                full=np.concatenate([np.column_stack((raw,np.full(len(raw),j),np.full(len(raw),i)))for i in range(3)for j in range(3)])
                ids=np.flatnonzero((pairs==load('r3limit')[1]).all(1))
                for j in ids:
                    k=int(np.flatnonzero(mask)[j])
                    test=inspect(x[j],G[pairs[j,0]],full,np.longdouble)
                    assert test['tir']==test['absent']==0
                    diagnostic.append(dict(number=int(initial['number'][k]),predicted=x[j].tolist(),
                        cost=float(values['loss0'][k]),survived=bool(k in values['kept0']),maximum=test['maximum']['product']))
        result=ab.review(name,row,5,sets[1],cat)
        rec=dict(row=row,file=q['file'],data=result,changed=q['altered'],restored=q['returned'],from_reset=bool(mask[win]),
             geometry_error=err,previous=origin['winner']['score'],design_case=diagnostic)
        ab.put(dest,rec)
        print(key,rec['previous'],result['winner']['score'],rec['from_reset'],len(diagnostic))

def report(name):
    p=(air if name=='r3air'else slope).plan(name)
    rows=[ab.get(name+'_audit_'+r['key'])for r in p['rows']]
    assert [z['row']for z in rows]==p['rows']
    changed=sum(z['changed']for z in rows)
    a=np.array([z['previous']for z in rows]);b=np.array([z['data']['winner']['score']for z in rows])
    d=dict(plan=ab.h(ab.path(name+'_plan')),conditions=len(b),slots=p['rays'],attempts=p['roots'],
        before_hits=int(sum(a<.00430065)),after_hits=int(sum(b<.00430065)),mean=float(b.mean()),
        better=int(sum(b<a-1.e-9)),worse=int(sum(b>a+1.e-9)),best=float(b.min()),worst=float(b.max()),
        changed=changed,restored=sum(z['restored']for z in rows),from_reset=sum(z['from_reset']for z in rows),
        max_delta=max(abs(z['data']['winner']['delta'])for z in rows),max_geometry_error=max(z['geometry_error']for z in rows),
        checked=sum(z['data']['checked']for z in rows),design_case=rows[0])
    print(name,[(k,v)for k,v in d.items()if k not in ('design_case','plan')])
    ab.put(name+'_report',d)

if __name__=='__main__':
    dict(audit=audit,report=report)[sys.argv[1]](*sys.argv[2:])
