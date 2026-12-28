"""Independent uncompressed MTF ranking after a real catalogue correction."""
from x4contact import joint
from optical import *
import csv

def rank(prefix,count):
    n=int(count);rows=[]
    for j in range(n):
        key=prefix+str(j)
        assert key.startswith('x4')
        if not Path('models/'+key+'.json').exists():continue
        cfg=json.load(open('models/'+key+'.json'))
        z,I=load(key)
        d=mtf(joint(np.r_[z,cfg['efl'],cfg['fno']],I),256)
        rows.append([key,d['score'][0],float(np.min(d['absorption_only_transmission'])),cfg['margin']])
    rows.sort(key=lambda p:p[1])
    dst=Path('runs/'+prefix+'_rank256.csv')
    with dst.open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['source','predicted_256','minimum_bulk','surrogate_geometric_slack']);w.writerows(rows)
    print(prefix,'actual',rows[:4],flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:rank(*s.split(','))

