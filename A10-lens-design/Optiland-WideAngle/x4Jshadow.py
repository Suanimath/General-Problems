"""Reoptimize after changing one hard bound and compare value derivatives."""
from x4contact import *
from x4mutual import prices

def experiment(key,threshold='.630',delta='.001'):
    assert key.startswith('x4')
    t=float(threshold);h=float(delta)
    if not Path('runs/'+key+'_prices.json').exists():prices(key,key,threshold)
    p=json.load(open('runs/'+key+'_prices.json'))
    assert p['floor']==t and p['residual']<2.e-6
    lam=sum(v for k,v in p['prices'].items()if k.startswith('T_'))
    assert lam>0
    tick=time.monotonic();records=[]
    for gain in [-h,0.,h]:
        job,y=setup13(key,.1,t+gain)
        job.__class__=Contact
        history=[]
        with contextlib.redirect_stdout(io.StringIO()):
            y=merge(solve(job,y,8,10,13,256,True,lm=5.e-7,marker=history))
        r,g,_=state(job,y,8,10,256)
        assert min(g.v)>-1.e-7 and abs(min(job.T.v)-(t+gain))<1.e-7
        d=mtf(joint(y,job.I),256)
        records.append(dict(target=t+gain,minimum=min(job.T.v),slack=min(g.v),value=val(r),independent=d['score'][0],
            independent_T=float(np.min(d['absorption_only_transmission'])),accepted=history[-1]['accepted']))
        print('trial',key,records[-1],flush=True)
    d1=(records[2]['value']-records[0]['value'])/(2.*h)
    d2=(records[2]['independent']-records[0]['independent'])/(2.*h)
    result=dict(src=key,baseline=t,h=h,price=lam,observed=d1,relative_error=abs(d1-lam)/abs(lam),
         independent=d2,relative_error_independent=abs(d2-lam)/abs(lam),elapsed=time.monotonic()-tick,steps=records)
    Path('runs/'+key+'_price_test.json').write_text(json.dumps(result,indent=1)+'\n')
    print('sensitivity',key,lam,d1,d2,result['relative_error'],round(result['elapsed'],2),flush=True)
if __name__=='__main__':experiment(*sys.argv[1:])

