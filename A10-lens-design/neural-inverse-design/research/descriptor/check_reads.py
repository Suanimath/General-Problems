"""Exercise the input log, including imports. Do not run any optimizer."""
from ld_inputs import DATA,watch,require,read,save
prefix=DATA/'LD02a'
root=DATA/'LD01m'
log=watch(prefix,root)
import joint_ldg
require(read(prefix/'first.json')['seed']==20260415,'seed')
require(joint_ldg.hm.catalog()[0].shape==(120,3),'catalogue')
for w in ('4a','5c','7b'):joint_ldg.samples(w,5)
denied=[]
for p in (DATA/'DG00/input.json',DATA/'DG32/subset.json',prefix/'records.json'):
    try:read(p)
    except RuntimeError as exc:denied.append(str(exc))
    else:raise AssertionError('unexpected read')
require('LD01m/catalog.json' in log,'glass source not verified')
save(root/'isolation.json',dict(denied=denied,reads=log))
print(log,denied)

