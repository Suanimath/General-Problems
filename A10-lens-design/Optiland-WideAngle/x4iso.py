"""Amplitude-only test with legal equal-index materials.
For each subset, replace Rubin-grey by Rubin-clear, whose real indices
are bitwise identical at all three wavelengths in the frozen catalogue.
Geometry, stop, ray positions, wave aberration and spatial frequency scale
are unchanged. Only the source prescription is judged by the official CLI.
"""
from pathlib import Path
import itertools,json,numpy as np,sys
from optical import beam,correlate,para,pixels,path,wl,prescription,mtf
from model import names,load,G
from x4path import alpha,grey

def evidence(label,N):
    z,I=load(label);p=json.load(open('models/'+label+'.json'))
    clear=names.index('MISC:Rubin-clear')
    assert np.array_equal(G[grey],G[clear])
    sites=np.flatnonzero(I==grey)
    states=[''.join(bits)for bits in itertools.product('cg',repeat=len(sites))]
    values={s:np.zeros((4,2),complex) for s in states}
    upper={s:np.zeros((4,2)) for s in states}
    through={s:np.zeros((4,3)) for s in states}
    edge={s:np.zeros((4,3)) for s in states}
    jac={s:np.zeros((4,2,len(sites)),complex) for s in states}
    s,j,R=prescription(z,I,p['slot'],p['efl'],p['fno'],False)
    if p.get('joint'):
        assert p['contact_after_element']==3 and j==5 and s[j,1]==0. and s[j,0]==s[j+1,0]
        s=np.delete(s,j,axis=0)
    row=np.flatnonzero(s[:,3]!=1.)
    s[row,5:]=alpha[I]
    X=para(s,j)[2]
    pix,mask=pixels(N);P=np.vstack(([[0,0],[0,1],[0,-1],[1,0],[-1,0]],pix))
    at_edge=np.sum(pix*pix,axis=1)>.95**2
    for a,t in enumerate([0.,10.,20.,30.]):
      for w in [1,0,2]:
        eye=beam(s,j,R,t,w,P)
        if w==1:y0=eye[0,1]
        phi=2*np.pi*path(eye[5:],eye[0],X)/wl[w]
        components=[]
        for k in sites:
            ref=s.copy();ref[row[k],5:]=alpha[clear]
            E=beam(ref,j,R,t,w,pix)
            assert np.array_equal(E[:,:5],eye[5:,:5])
            components.append(np.log(eye[5:,5]/E[:,5]))
        gradient=np.array(components)
        for state in states:
            remove=np.array([b=='c' for b in state])
            A=eye[5:,5]*np.exp(-gradient[remove].sum(axis=0))
            Z=A@A;through[state][a,w]=Z/len(A);edge[state][a,w]=(A[at_edge]@A[at_edge])/at_edge.sum()
            mu=2*(gradient@(A*A))/Z
            U=np.zeros((N,N),complex);U[mask]=A*np.exp(1j*phi)
            J=np.zeros((len(sites),N,N));J[:,mask]=gradient
            for orient,v in enumerate([eye[1,3]-eye[2,3],eye[3,2]-eye[4,2]]):
                lag=20.*wl[w]*(N-1)/abs(v)
                f=int(lag);theta=lag-f
                ph=U if not orient else U.T
                h=J if not orient else np.swapaxes(J,1,2)
                b=np.exp(-40j*np.pi*(eye[0,1]-y0)*(1-orient))/3.
                for k,q in [(f,1.-theta),(f+1,theta)]:
                    c=ph[:-k]*np.conj(ph[k:]);c=np.conj(c)if v>0 else c
                    arg=c*b*q/Z
                    values[state][a,orient]+=arg.sum()
                    upper[state][a,orient]+=abs(arg).sum()
                    jac[state][a,orient]+=np.einsum('ab,iab->i',arg,h[:,:-k]+h[:,k:])-arg.sum()*mu
    states_v={}
    for state in states:
        m=abs(values[state])
        f=np.mean((1.-m)**2)
        g=np.einsum('ab,abi->i',.25*(m-1.)*np.conj(values[state])/m,jac[state]).real
        upper_score=np.mean((1.-upper[state])**2)
        states_v[state]=dict(score=f,mtf=m.tolist(),amplitude_bound=upper_score,phase_cost=f-upper_score,
          transmission=through[state].tolist(),rim_to_average=(edge[state]/through[state]).tolist(),
          transmission_minimum=through[state].min(),gradient_log_perturbation=g.tolist())
        print(label,N,state,float(f),float(upper_score),float(through[state].min()),g,flush=True)
    base='g'*len(sites);test='c'*len(sites)
    main=json.load(open('models/'+label+'.report.json'))
    assert main['official']and main['eligible']
    if N==256:assert abs(main['score']-states_v[base]['score'])<1.e-10
    alt=I.copy();alt[sites]=clear
    outer=s.copy();outer[row,5:]=alpha[alt]
    calculated=mtf((outer,j,R),N)['score'][0]
    assert abs(calculated-states_v[test]['score'])<1.e-12
    doc=dict(key=label,N=N,grey_positions=(sites+1).tolist(),n=G[grey].tolist(),alpha_clear=alpha[clear].tolist(),
        alpha_grey=alpha[grey].tolist(),states=states_v,source_official=main['score'],clear_check=calculated,
        interpretation='Binary states c=Rubin-clear and g=Rubin-grey, identical indices. Other states independently traced, unsubmitted.')
    Path('runs/'+label+'_iso_'+str(N)+'.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':evidence(sys.argv[1],int(sys.argv[2]))
