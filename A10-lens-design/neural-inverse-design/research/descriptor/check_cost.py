"""LD01i. Fail-closed resource checks on archived designs. No search or adjustment."""
from search_cost import *
from fast_dg import Bundle
def block(fun):
    try:fun()
    except Exhausted as ex:return str(ex)
    raise AssertionError('expected a hard stop')
def main():
    root=DATA/'LD01i';guard=Guard(root)
    rows=read(DATA/'DG32/subset.json')
    test=Meter(dict(calls=1000000,gradients=1000,cpu_cap=100.,wall_cap=900.),guard)
    L=Search(test)
    test.mark('check')
    expected=Counter()
    diff=0.
    for case in rows.values():
        z,g=point(case)
        for mech in (False,True):
            L.real_stop=mech
            v=L.packet('5c')
            ref=Mechanical(L,samples('5c'),7,-1.) if not mech else None
            for grad in (False,True):
                for probe in (False,True):
                    p=v.work(z,grad,not probe,probe)
                    r=30 if probe else v.e.packet
                    expected['gradients'if grad else'calls']+=1
                    expected['derivative_rays'if grad else'rays']+=r
                    if ref:
                        s=ref.work(z,grad,not probe,probe)
                        diff=max(diff,max((np.max(abs(a-b)) if a.size else 0.)for a,b in zip(p,s)))
        u=L.nominal(z)
        expected.update(calls=1,rays=nominal.COST)
        require(abs(u['value']-case['F'])<2.e-11,'nominal mismatch')
    v=L.packet('5c')
    bad=z.copy();bad[0]=40.
    for grad in [False,True]:
        try:v.work(bad,grad)
        except ArithmeticError:pass
        else:raise AssertionError('invalid optical example was accepted')
        expected['gradients'if grad else'calls']+=1
        expected['derivative_rays'if grad else'rays']+=v.e.packet
    test.algebra('checks',6500);expected['algebraic']+=6500
    for key,c in zip(COLUMNS,['value_calls','value_rays','jac_calls','jac_rays']):
        expected[key]+=L.stop_bill[c]
    require(test.count==expected and diff==0.,'independent totals')
    first=test.count.copy()
    test.soft=test.count['gradients']+1
    errors=[block(lambda:v.work(z,True))]
    test.soft=test.limits['gradients']
    errors.append(block(lambda:test.algebra('unreachable',test.available()[0]+1)))
    require(test.count==first and test.failures['check/optic']==2,'attempt accounting')
    test.mark('done')
    record=dict(**test.export(),independent=expected,aim=L.stop_bill,max_change=diff,refusals=errors)
    save(root/'check.json',record)
    print(record['spent'],errors,test.failures)
if __name__=='__main__':main()

