"""C18. Certify the nominal tolerance, axial clearance and support of the entry cone."""
from spectral import *
from errors import serial
from intervals import RealMerit,certify

def check_geometry(name):
    k=case(name,1)
    c=k['c'];t=k['gaps']
    radii=list(map(A,('10.45','10.45','5.80','5.80','7.25','7.25')))
    must(all(abs(a*r)<1 for a,r in zip(c,radii)),'real caps')
    z=[a*r*r/(1+(1-(a*r)*(a*r)).sqrt()) for a,r in zip(c,radii)]
    start=[min(A(0),a) for a in z]
    end=[max(A(0),a) for a in z]
    gaps=[t[i]+start[i+1]-end[i] for i in range(5)]
    gaps[3:4]=[2-end[3],3+start[4]]
    gaps.append(t[5]-end[5])
    must(min(gaps)>1,'uniform axial clearance even for unequal intersection radii')
    support=radii[0]+abs(z[0])*k['beta']+A('5.5')
    must(support<18,'physical first hit lies within the cone tested')
    # Validate the real-number objective on the exact same interval input.
    J=RealMerit(branch_check=True)(c[:5]).a
    return dict(c=c,edge_sag=z,lower_separations=gaps,track=sum(t),stop=k['stop'],support=support,J=J)

def main():
    ctx.prec=224
    v=read(BASE/'data/C03/cert/min00.json')['certificate']
    cert=certify(v['center'],v['radius'],True)
    ref=check_geometry('reference')
    new=check_geometry('protected')
    must(all(A(x,v['radius']) in box for x,box in zip(v['center'],ref['c'])),'reference enclosure')
    must(new['track']<ref['track'],'shorter')
    ratio=new['J']/ref['J']
    must(1<ratio<A('1.001'),'nominal merit tolerance')
    print('nominal ratio',ratio,'track saved',ref['track']-new['track'],'clearance',min(new['lower_separations']))
    save(FOLDER/'enclosures/nominal.json',serial(dict(reference=ref,protected=new,ratio=ratio,
          real_stationary_point=cert)))
if __name__=='__main__':main()
