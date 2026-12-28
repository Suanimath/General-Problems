"""Independent discrete pupil-correlation checks for the GPU shortlist."""
from precheck import *
def shortlist(src,n,tag,N=48):
 p=np.load('models/'+src+'.npz')
 z=p['z'];I=p['I'];F=float(p.get('fno',fnum));E=float(p.get('efl',efl));slot=int(p.get('slot',MODE))
 rank=[]
 for j in range(min(len(z),n)):
  try:
   a=prescription(z[j],I[j],slot,E,F,False)
   d=mtf(a,N)
   check=precheck(a,nr=8)
   sc=d['score'][0];q=check
   penalty=max(q['max_d']-.01995,0.)*.3+max(1.-q['edge'],2.-q['center'],q['ttl']-80.,12.-q['bfd'],-q['air'],-q['minL'],0.)*.0005
   rank.append((sc+penalty,sc,j,float(q['max_d']),float(q['minL'])))
  except ValueError:continue
 rank.sort()
 print(src,len(rank),'best',rank[:4])
 for m,(_,sc,j,d,l) in enumerate(rank[:8]):
  save(tag+str(m),z[j],I[j],slot,E,F,predicted=float(sc))
  if m<2:report(tag+str(m),96,atten=True)
 json.dump(rank,open('runs/'+tag+'_rank.json','w'))
if __name__=='__main__':
 for src in sys.argv[2:]:shortlist(src,int(sys.argv[1]),'best'+src)
