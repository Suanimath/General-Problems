"""Compare orderings by surviving prefixes at fixed small trust radii."""
from q4_pivot import *
def profile(tag,rm='.625',rz='1.65',rms='.16865',work='18000000',style='1'):
    a=dict(np.load('models/'+tag+'.npz'))
    ranks=[]
    for s in ('021543 012543 012453 012345 013425 012435 021435 021453 021345 025134 014325 014523 015423 '
        '102543 120345 125034 132504 142053 152043 152403 154203 201543 204153 210453 210543 215043 214503 253104 '
        '230145 245013 251043 301524 321504 340125 342510 405213 421503 452031 502134 512034 521043 524013').split():
        I,doc=scan(a,list(map(int,s)),float(rm),float(rz),float(rms),maxwork=int(work),style=int(style))
        z=np.array(doc['counts'])
        ranks.append((not doc['complete'],doc['elapsed'],z[:,1].sum(),s,len(I)))
    for stopped,sec,counts,s,n in sorted(ranks)[:8]:
        print(tag,s,round(sec,5),counts,n,'incomplete'if stopped else 'complete')
if __name__=='__main__':profile(*sys.argv[1:])
