"""Re-price candidate swaps with specified real catalog positions locked."""
from x4T import *
def price(src,dst,lock,floor='0.49',bind='0'):
    assert dst.startswith('x4')
    def initialized(*args,**kwargs):
        kwargs["gridstep"]=.125
        if int(bind):job,x=bright(*args,**kwargs,floor=float(floor))
        else:job,x=setup(*args,**kwargs)
        job.lock[:]=[str(j+1)in lock for j in range(8)]
        assert job.lock[job.I==grey].all()
        return job,x
    f=x4price.sweep
    bound=FunctionType(f.__code__,dict(f.__globals__,setup=initialized),f.__name__,f.__defaults__)
    bound(src,dst,'real',floor)
if __name__=='__main__':price(*sys.argv[1:])

