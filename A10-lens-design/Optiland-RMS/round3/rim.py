"""Full-rim clearance check between official field points using a different tracer."""
from physical_check import *
def verify(key,step=.1,azimuths=1440):
 p=Prescription(key)
 orig=p.f
 assert orig[p.l,5]>=p.a-2.e-9
 # Aim at the actual physical radius p.a. Report clearance to non-stop faces,
 # excluding the exactly-zero distance to the stop rim by definition.
 S=orig.copy()
 S[p.l,5]=np.inf
 angles=np.linspace(0.,14.,round(14/step)+1)
 phi=np.arange(azimuths)*2*np.pi/azimuths
 xy=np.column_stack([np.cos(phi),np.sin(phi)]);N=len(xy)
 out=np.empty((3,N,4));records=[]
 for a in angles:
  ret=build().shoot(len(S),p.l,N,np.deg2rad(a),p.a,S.ctypes.data,xy.ctypes.data,out.ctypes.data)
  assert ret==0,(a,ret)
  records.append([a,*np.min(out[:,:,2],axis=1),np.max(out[:,:,3])])
 mat=np.array(records)
 np.savetxt('runs/rim_'+key+'.csv',mat,header='field_deg,F_nonstop_mm,d_nonstop_mm,C_nonstop_mm,max_stop_miss_mm',delimiter=',',comments='')
 result=dict(key=key,angles_deg=len(angles),azimuths=azimuths,wavelengths=3,rays=len(angles)*azimuths*3,min_nonstop_mm=float(mat[:,1:-1].min()),max_stop_miss_mm=float(mat[:,-1].max()))
 print(result)
 json.dump(result,open('runs/rim_'+key+'.json','w'),indent=2)
 assert result['min_nonstop_mm']>0 and result['max_stop_miss_mm']<1.e-9
if __name__=='__main__':verify(sys.argv[1])
