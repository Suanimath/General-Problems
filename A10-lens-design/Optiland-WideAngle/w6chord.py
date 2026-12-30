"""Second-order aperture loss and the true two-disc overlap.
Apply the same optical derivative checks and GN comparisons as w6slope.
"""
from pathlib import Path
import argparse
from w6gpu import cp,NC,NY,pulse
import w6slope as original

def chamber(s):
    src=Path('w6chord.cuh').read_text()
    head=src[:src.index('KERNEL void sPoly')]
    code=s.replace('constexpr int NR=8*31;',head)
    i=code.index('DEV void sLocate',code.index('DEV double slopePhi'))
    code=code[:i]+code[code.index('DEV double sRim',i):]
    fan=code[code.index('KERNEL void fan'):code.index('// Evaluate each color')]
    fan=fan[:fan.index('    bool interior')]+r'''
    int group=blockIdx.y,p=i,j=i;
    bool interior=group<12;
    double x=0.,y=0.;
    bool used=interior?p<PN:j<ND;
    '''+fan[fan.index('double a=interior'):]
    fan=fan.replace('if(interior)sLocate','if(used&&interior)sLocate')
    fan=fan.replace('if(interior)out[b*192+i]','if(interior&&used)out[b*12*PN+group*PN+i]')
    mono=code[code.index('// Evaluate each color'):code.index('KERNEL void sPoly')]
    mono=mono.replace('b*192+j*16','b*(12*PN)+j*PN').replace('i<16;i++','i<PN;i++')
    mono=mono.replace('e+=s*.1;eh+=s*.1*u*u;','e+=s*chordWeight(i-6);eh+=s*chordWeight(i-6)*u*u;')
    prefix=code[:code.index('KERNEL void fan')]+fan+mono+src[src.index('KERNEL void sPoly'):]
    tail=code[code.index('KERNEL void sEnd'):]
    tail=tail.replace('i>=192||i%16','i>=12*PN||i%PN').replace('i/16,w','i/PN,w').replace('b*192+i','b*12*PN+i')
    tail=tail.replace('b*192+16*g','b*12*PN+PN*g').replace('sLocate(i%16','sLocate(i%PN')
    return prefix+'\n'+tail
class Chord(original.Slope):
    def __init__(self,air=False,adapt=None):
        super().__init__(air=air,adapt=chamber if not adapt else lambda x:adapt(chamber(x)))
        self.nr=8*73
    def evaluate(self,states,calibrate=False):
        b=len(states)
        K=self.K
        env=cp.zeros((b,self.env_size))
        pts=cp.empty((b,360,16))
        mono=cp.empty((b,24,3))
        c=cp.empty((b,NC))
        q=cp.empty((b,NY))
        residual=cp.empty((b,self.nr))
        K('fan',(b,13),64,states,env,pts)
        if calibrate:
            diag=cp.zeros((b,12));bad=cp.zeros(b,cp.int32)
            K('sCal',(b,),384,states,pts,diag,bad)
        K('sMono',(b,),32,states,pts,mono,env)
        K('sPoly',(b,8),128,states,pts,mono,residual,q,env)
        K('geom',(b,),1,states,env,c,q)
        K('sEnd',(b,),1,mono,residual,q)
        if calibrate:
            pulse()
            self.check=dict(slopes=diag.get().tolist(),bad=bad.get().tolist(),per_color=mono.get().tolist(),
                            order='max_error_then_max_value_ux_uy_x_y_logA_wave_mm')
            ok=cp.all(diag[:,:6]<cp.asarray([2.e-6,2.e-6,3.e-5,3.e-5,2.e-6,2.e-7]))
            if not (ok & cp.all(bad==0)).item():
                print('checks failed',self.check['slopes'],self.check['bad'])
                raise RuntimeError('pupil derivative')
        return residual,c,q
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--inputs',nargs='+',default=['KWp3','KTp2','s4ash','vH7'])
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--mode',type=int,nargs='+',choices=(0,1,2),default=[0,1,2])
    # Reuse the comparison harness in the same processes, outside the queue
    # no component of this module can score a prescription.
    original.Slope=Chord
    original.calibrate(p.parse_args())
