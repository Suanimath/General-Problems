"""Standalone Python reader and arithmetic self-check for the node tables.
Run python export_nodes.py in the repository, or place the CSV next to the script.
Each ray represents its reflected pair under x -> -x. Both weights are averages.
For the original 412 sum, multiply a four-ring expectation by 18.
"""
import csv,json,math
from pathlib import Path
BASE=Path(__file__).resolve().parent
def load(path):return json.loads((BASE/'data'/path).read_text())
def generate():
    def rows(kind,d,e,g):
        for i,(x,y,w,*b) in enumerate(g):
            yield [kind,d,e,len(g),i,x,y,w,b[0] if b else 0.]
    yield from rows('disk',5,0,load('C06/uniform.json')['xyw'])
    for d in [4,6,7,9,11,13,15,17,19]:
        yield from rows('disk',d,0,load(f'C07/cert/d{d:02}.json')['certificate']['xyw'])
    for d in [3,5,7,9]:
        yield from rows('joint',d,d,load(f'C16/d{d:02}.json')['grid'])
    for d,e in [(5,7),(5,9),(7,9),(7,11),(9,11)]:
        yield from rows('joint',d,e,load(f'C19/cert/d{d}_{e}.json')['grid'])
    q=[]
    for s,t,w in load('C05/minimum.json')['upper']['orbits']:
        for sign in ([-1,1] if t else [1]):
            q.append([math.sqrt(s-t),sign*math.sqrt(t),w/(36 if t else 18)])
    yield from rows('rings412',5,0,q)
    yield from rows('rings412',6,0,load('C10/six.json')['certificate']['xyw'])

def rules(path=BASE/'ray-nodes.csv'):
    out={}
    with open(path,encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            key=(row['measure'],int(row['degree_area']),int(row['degree_rim']))
            out.setdefault(key,[]).append(tuple(float(row[k]) for k in ['x','y','area_weight','rim_weight']))
    return out
def check(data):
    for (kind,d,e),grid in data.items():
        for x,y,w,b in grid:
            if not(0<=x and x*x+y*y<1+1.e-13 and w>0 and b>=0 and
                  (not b or abs(1-x*x-y*y)<1.e-13)):raise ValueError('domain')
        def ref(i,j):
            if kind=='rings412':
                return math.fsum(r**(2*i+j)*math.cos(math.pi*k/(n-1))**j/18
                     for n,r in enumerate((.4,.7,.9,1.),3) for k in range(n))
            return 0 if j%2 else math.comb(j,j//2)/(2**j*(i+j//2+1))
        err=max(abs(math.fsum(w*(x*x+y*y)**i*y**j for x,y,w,b in grid)-ref(i,j))
                  for i in range(d+1) for j in range(d-i+1))
        if e:
            err=max(err,max(abs(math.fsum(b*y**j for x,y,w,b in grid)-
                       (0 if j%2 else math.comb(j,j//2)/2**j)) for j in range(e+1)))
        if err>=1.e-12:raise ArithmeticError(f'{kind} {d} {e} {err}')
        print(kind,d,e,len(grid),f'{err:.3g}')

def variance(grid,trace):
    """trace(x,y) -> (image_x,image_y) for one centered system and field.
    Applies directly to the sampling measure in the table. A physical Jacobian
    weight must be included separately if sampling the real stop.
    """
    ray=[(trace(x,y),w) for x,y,w,b in grid]
    c=math.fsum(w*y for (x,y),w in ray)
    return math.fsum(w*(x*x+(y-c)**2) for (x,y),w in ray)
if __name__=='__main__':
    if (BASE/'data/C19/cert').exists():
        with (BASE/'ray-nodes.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['measure','degree_area','degree_rim','rays','index','x','y','area_weight','rim_weight'])
            w.writerows(generate())
    data=rules()
    if len(data)!=21:raise ValueError('rule count')
    check(data)
