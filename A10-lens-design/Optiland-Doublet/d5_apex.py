"""Run paired-history proposal sweeps. D5 single-ray reconstruction tests
are independent of the CUDA path. Gate and trace are shared with d5_sweep.
"""
import d5_sweep as sweep
from d5_two import *

def source():
    src=Path('d5_propose.cu').read_text()
    draw=Path('d5_draw.cu').read_text()
    head=src[:src.index('    int mode=epoch%12;')]
    tail=src[src.index('    atomicAdd(stats+(neg?0:8),nr);'):]
    return '#define D5 __device__ __forceinline__\n'+Path('d5_apex.cu').read_text()+head+draw+tail
def test(src='d5_apexToy'):
    u=np.load('models/'+src+'.npz')
    mistakes=[];h=[];by={};N=0
    for v,i,s,m in zip(u['z'],u['I'],u['s'],u['H']):
        K=int(m[9]);L=m[6]
        if min(v[3],v[5])<=.200002 or v[4]<.000003:continue
        a=select(v,i,L,K);ref=np.r_[m[:3],v[3]*10./(100.+v[8]),m[7:9]]
        b=launch(ref,i,L,K,100+v[8])
        err=max(abs(a-ref));dy=max(abs(b[:6]-v[:6]))
        h.append([err,dy]);by[K]=by.get(K,0)+1;N+=1
        if dy>1.e-4 or err>1.e-7:mistakes.append([int(m[11]),K,err,dy])
    record=dict(src=src,kept=len(u['I']),verified=N,colors=by,maxerr=np.max(h,0).tolist(),
           quantile_99=np.quantile(h,.99,axis=0).tolist(),outliers=mistakes)
    print('check',str(record)[:450])
    Path('runs/'+src+'_check.json').write_text(json.dumps(record,indent=1)+'\n')
    assert not mistakes and N>20
def main(*args):
    assert not sweep.host
    sweep.proposal_source=source
    sweep.sweep(*args)
    test(args[0])
if __name__=='__main__':
    if sys.argv[1]=='test':test(*sys.argv[2:])
    else:main(*sys.argv[1:])
