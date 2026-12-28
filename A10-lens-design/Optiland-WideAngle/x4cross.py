"""Transfer an absorbing interface and an achromatic correction group together."""
import numpy as np,json,sys
from pathlib import Path
import x4trail as tr
from x4forced import constraints,load,grey,names,alpha,G
from types import FunctionType
def selection(spec):
    key,donor,positions,force=spec.split(':')
    I=load(key)[1].copy()
    if positions:
        K=load(donor)[1].copy()
        for k in positions:I[int(k)-1]=K[int(k)-1]
    for j,c in constraints(force).items():I[j]=c
    return key,I
def bounded(x,target,task,N,nominal,reg):
    return tr.arc(x,target,task,N=140,nominal=.18,reg=4.e-5)
def relax(tag,specs,variant):
    f=tr.chart
    execute=FunctionType(f.__code__,dict(f.__globals__,arc=bounded,select=selection),f.__name__,f.__defaults__)
    for i,spec in enumerate(specs):
        label=tag+str(i)
        assert label.startswith('x4')
        if Path('runs/'+label+'_trail.json').exists():continue
        try:execute(spec,label,variant)
        except (ValueError,ArithmeticError,AssertionError)as exc:
            print('failed',label,type(exc),str(exc)[:125],flush=True)
if __name__=='__main__':
    routes=[
        'x4sky:::8g','x4sky:::1g8g','x4sky:::1g','x4pearl:::3g',
        'x4sky:x4pearl:67:8g','x4sky:x4pearl:4567:8g','x4sky:x4pearl:467:8g','x4sky:x4pearl:27:8g',
        'x4pearl:x4sky:24567:3g','x4pearl:x4sky:2457:3g','x4pearl:x4sky:2567:3g','x4pearl:x4sky:12567:3g',
        'x4pearl:x4sky:1234567:8g','x4pearl:x4sky:12357:8g','x4pearl:x4sky:13567:8g','x4sky:::5s8g',
        'x4pearl:::5g','x4sky:::5g8g','x4sky:x4pearl:46:5g8g','x4pearl:x4sky:2456:3g',
        'x4pearl:::3s','x4pearl:::3s5s','x4sky:::1g5s8g']
    relax(sys.argv[1],routes[int(sys.argv[2]):int(sys.argv[3])],sys.argv[4])
