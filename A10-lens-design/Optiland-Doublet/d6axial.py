"""Same ordered catalogue, rankers, checks and solver as d6height.
Only the optical inverse is different. CUDA FP64. Run within GPUQ.
"""
import argparse
from pathlib import Path
from functools import lru_cache
from d6split import Split,background,section,EXTRA_FLAGS
from d6height import runjob,cp,run,launch,alloc
@lru_cache(None)
def lib(energy=False,relative_petzval=1.,relative_t1=1.,expander=False,simplex=None,rows=None,refit=None,focal=None,affine=None,band=None,prepack=False):
    sign=Path('d6sign.cu').read_text()
    previous=Path('d6height.cu').read_text()
    atlas=Path('d6gpu_atlas.cu').read_text()
    optical=Path('d6axial.cu').read_text()
    if energy:
        inverse='d6mixed.cu' if energy in ('mixed','power') else 'd6energy.cu'
        body=Path(inverse).read_text()
        if energy=='power':
            # Reuse the four direct response scalars and the first lens.
            # Calibration uses the input power and thickness. Design variants
            # use the requested targets only for non-reference glass pairs.
            body=body[:body.index('double D=A-h,P=')]+Path('d6power.cu').read_text()
            body=body.replace('double t1,A,C,','double power_target,varA[2],t1,A,C,')
            body=body.replace('t1=o[4];',f'''
              bool self=true;for(int k=0;k<6;k++)self&=base[k]==g[k];
              t1=o[4]*(self?1.:{relative_t1!r});
              power_target=b.P*(self?1.:{relative_petzval!r});
            ''')
            previous=(previous.replace('F.space(r.axis);C.space(r.axis);','F.space(S[7]);C.space(S[7]);')
                .replace('s[7]-r.M.a*r.f','s[7]-h.A*r.f').replace('q[9]=h.low','q[9]=h.A'))
        optical=(optical[:optical.index('struct DHGeometry{')]+
             body+optical[optical.index('DHD double finiteIdentityDH'):])
        if energy in ('mixed','power'):
            mark='err=fmax(err,fabs(W-b.goal[j+1]));'
            if optical.count(mark)!=1:raise ValueError('lateral test')
            optical=optical.replace(mark,mark+'''
              DM4 response;response.compute(o,G);
              double test=(b.M.a*(p.d-m.d)-b.M.c*(p.b-m.b))/(2.*step);
              err=fmax(err,fabs(test-response.lateral(G,k)));
            ''')
    if simplex is not None:
        assert not energy and not expander
        globals_src=''.join('constexpr double SIMPLE_'+k+'='+repr(u)+';'+chr(10) for k,u in zip(('A','E','T1','ALPHA','BETA'),simplex))
        mixed=Path('d6mixed.cu').read_text()
        body=globals_src+mixed[:mixed.index('struct DHGeometry{')]+Path('d6simplex.cu').read_text()
        optical=optical[:optical.index('struct DHGeometry{')]+body+optical[optical.index('DHD double finiteIdentityDH'):]
        previous=(previous.replace('F.space(r.axis);C.space(r.axis);','F.space(S[7]);C.space(S[7]);')
                  .replace('s[7]-r.M.a*r.f','s[7]-h.A*r.f').replace('q[9]=h.low','q[9]=h.A'))
    if rows is not None:
        assert not energy and simplex is None and (not expander or affine is not None)
        consts="".join("constexpr double DR_"+k+"="+repr(u)+";"+chr(10) for k,u in zip(("SCALE_X","SCALE_T","ZFAC","UFAC","MAXT","MAXX","GC","FOCUS"),rows))
        if len(rows)>6:
            import json
            data=json.loads(Path('runs/d5gc_target.json').read_bytes())
            desired=[d['target']['1.0']['change'] for d in data if d['key'] in ('d5_bestApex','r3fit90172')]
            if len(desired)!=2 or any(len(d)!=5 for d in desired):raise ValueError('G-C source')
            consts+='#define DR_GC_TABLE '+json.dumps(desired).replace('[','{').replace(']','}')+'\n'
            optical=optical.replace('struct DHRef {','struct DHRef { int ordinal;').replace('b.make(o,G);','b.make(o,G);b.ordinal=i;')
        recipe=Path("d6rows.cu").read_text()
        if band is not None:
            assert affine is None and focal is None and not expander
            for name,val in zip(('FRONT','GAP','REAR','POST','UL','UH','PL','PH'),band):
                consts+=f'constexpr double BW_{name}={val!r};\n'
            recipe='\n'.join(Path(f).read_text() for f in ('../o6quarter.cuh','../o6band.cuh','d6band.cuh'))
            mod,seed=band[-2:]
            mark='if(!use[i]||!use[j])return;'
            assert previous.count(mark)==1
            previous=previous.replace(mark,mark+f'''
                unsigned shortset=(unsigned(pair)+{seed}u)*281131439u;
                shortset^=shortset>>15;shortset*=39686649u;shortset^=shortset>>16;
                if(shortset%{mod}u!=0u)return;
            ''')
            previous=previous.replace('cc[10]+=(w==1);','')
            previous=previous.replace('cc[0]=1;','cc[10]=h.cut;cc[0]=1;')
            optical=optical.replace('if(!h.recover(a,b,G,S,p,q)){atomicAdd(bad,1);continue;}',
                    'if(!h.recover(a,b,G,S,p,q))continue;')
        if affine is not None:
            assert focal is None
            for k,value in zip(("BEND","T","G","POWER","ADAPT","T2","VMIN","RESIDUAL","SECOND"),affine):
                consts+=f'constexpr double AF_{k}={value!r};\n'
            recipe=Path("d6affine.cu").read_text()
            if len(affine) in (10,12):
                shape=len(affine)==12
                consts+=f'constexpr double AF_RANGE={affine[9]!r};\n'
                knots=section(sign,'FDEV double evalsg','struct PolyAx6')
                knots=(knots.replace('isolate4sg','exteriorRoots')
                         .replace('coeff[5][5]={},tmp[5]','coeff[7][7]={},tmp[7]')
                         .replace('int deg=4;','int deg=6;')
                         .replace('double a=0.,u=p[0];','double a=-1.,u=evalsg(p,j,a);'))
                assert 'int deg=6;' in knots and 'a=-1.' in knots
                if shape:
                    consts+=f'constexpr double AF_BCURVE={affine[10]!r},AF_BTHICK={affine[11]!r};\n'
                    knots=(knots.replace('coeff[7][7]={},tmp[7]','coeff[10][10]={},tmp[10]').replace('int deg=6;','int deg=9;'))
                    assert 'coeff[10][10]' in knots
                consts+=knots
                gram=recipe[recipe.index('        for(int i=0;i<=2;i+=2){',recipe.index('double Z[4][3]')):recipe.index('        double yy=')]
                gram='    DHD void gramExit(const double*g,const double*tgt,double Z[4][3],double H[3][3]){\n        for(int i=0;i<3;i++)for(int j=0;j<3;j++)H[i][j]=0.;\n'+gram+'    }\n'
                recipe=recipe.replace('sol[3][8]','sol[6][8]').replace('nsol<3','nsol<6')
                recipe=(recipe[:recipe.index('    // Stationary cubic')]+gram+
                    Path('d6shape.cuh' if shape else 'd6exterior.cuh').read_text()+recipe[recipe.index('    DHD int solve'):])
                if shape:
                    recipe=recipe.replace('sol[6][8]','sol[9][8]').replace('nsol<6','nsol<9')
                    recipe=recipe.replace('        double yy=H[2][2],','        shapeWeight(o,base,g,H,self);shapeGram(H);\n        double yy=H[2][2],')
                    assert recipe.count('shapeWeight(o,base,g,H,self)')==1
                recipe=(recipe[:recipe.index('        if(!kind){')]+
                    '        if(kind)return profileExit(g,tgt,self);\n        add((yl*ye-yy*le)/det,(yl*le-ll*ye)/det,g,tgt,self);\n'+recipe[recipe.index('        return nsol;',recipe.index('    DHD int solve')):])
                recipe=recipe.replace('const double*h=sol[k];','const double*h=sol[k];y=h[1];Matrix6 fr=front(g[1]);B=fr.a;m=(-fr.c-1.)/(g[4]-1.);')
                assert 'y=h[1]' in recipe
            elif len(affine)==13:
                for k,value in zip(('FLOOR','BOUND','WEIGHT','FACES'),affine[9:]):
                    consts+=f'constexpr double AF_{k}={value!r};\n'
                recipe=(recipe[:recipe.index('    // Stationary cubic')]+
                    Path('d6prism.cuh').read_text()+recipe[recipe.index('    DHD int solve'):])
                recipe=(recipe[:recipe.index('        if(!kind){')]+
                    '        prism(g,tgt,H,kind!=0,self);\n'+recipe[recipe.index('        return nsol;'):])
                recipe=recipe.replace('Z[4][3],H[3][3]','Z[4][4],H[4][4]')
                recipe=recipe.replace('Z[i][2]=r*u*p.a;', 'Z[i][2]=r*u*p.a;Z[i][3]=r*u*p.c;')
                recipe=recipe.replace('Z[i+1][2]=r*u*p.b;', 'Z[i+1][2]=r*u*p.b;Z[i+1][3]=r*u*p.d;')
                recipe=recipe.replace('a<3;++a)for(int b=0;b<3;++b)','a<4;++a)for(int b=0;b<4;++b)')
                recipe=recipe.replace('const double*h=sol[k];','const double*h=sol[k];gap=h[5];B=front(g[1]).a;')
                assert 'Z[i+1][3]' in recipe and 'a<4;++a)' in recipe and 'gap=h[5]' in recipe
            elif len(affine)>9:
                assert len(affine)==11
                consts+=f'constexpr double AF_PETZ={affine[9]!r},AF_POST={affine[10]!r};\n'
                consts+=section(sign,'FDEV double evalsg','struct PolyAx6')
                recipe=recipe.replace('sol[3][8]','sol[4][8]').replace('nsol<3','nsol<4')
                recipe=(recipe[:recipe.index('    // Stationary cubic')]+
                    Path('d6section.cuh').read_text()+recipe[recipe.index('    DHD int solve'):])
                recipe=(recipe[:recipe.index('        if(!kind){')]+
                    '        sectionStationary(ref,g,tgt,H,kind!=0,self);\n'+recipe[recipe.index('        return nsol;'):])
            previous=previous.replace('cc[10]+=(w==1);','cc[10]+=(h.A>1.);').replace('q[9]=h.low','q[9]=h.A')
        if focal is not None:
            consts+=''.join('constexpr double FOCAL_'+k+'='+repr(x)+';\n' for k,x in zip(('XL','XH','TL','TH'),focal))
            consts+=f'constexpr unsigned FOCAL_SEED={focal[4]}u;\n'
            consts+=f'constexpr double FOCAL_GMIN={focal[5]},FOCAL_GMAX={focal[6]};\n'
            recipe=recipe[:recipe.index('// Coefficients fit')]+Path('d6focal.cu').read_text()
            previous=previous.replace('cc[10]+=(w==1);','cc[10]+=(h.A>1.);')
            previous=previous.replace('q[9]=h.low','q[9]=h.A')
        optical=optical[:optical.index("struct DHGeometry{")]+consts+recipe+optical[optical.index("DHD double finiteIdentityDH"):]
        previous=(previous.replace("F.space(r.axis);C.space(r.axis);","F.space(S[7]);C.space(S[7]);")
                  .replace("s[7]-r.M.a*r.f","s[7]-h.A*r.f")
                  .replace("cc[2]=(num==2);","cc[2]=(num>=2);"))
        optical=optical.replace("cs=fmin(cs,h.r.conditioning);","cs=j?fmax(cs,h.r.conditioning):h.r.conditioning;")
    if expander:
        # A coarse ranking with strict class priority. Preserve coverage by
        # allowing non-expanding starts only on empty expanding stripes.
        assert energy=='power' or affine is not None
        previous=previous.replace('cc[10]+=(w==1);','cc[10]+=(h.A>1.);')
        previous=previous.replace('if(y<cost[pair])','x=x/(1.+x)+(h.A>1.?0.:2.);y=y/(1.+y)+(h.A>1.?0.:2.); if(y<cost[pair])')
    if refit is not None:
        steps,ceiling=refit
        dense=section(sign,'FDEV double screen6sg','__device__ double hseq6')
        dense=dense.replace('screen6sg','drDense').replace('k<4;k++','k<8;k++')
        dense=dense.replace('double x=6.25*sqrt(.5*t),u[2],z[2];','''double l=6.25*sqrt(t),u[2],z[2];
       double X[]={.382683432365089772,.923879532511286756,.923879532511286756,.382683432365089772};
       double Y[]={.923879532511286756,.382683432365089772,-.382683432365089772,-.923879532511286756};''')
        dense=dense.replace('x,k<2?x:-x','l*X[k/2],l*Y[k/2]').replace('/12.','/24.').replace('/.0144','/.0288')
        if 'x,k<2' in dense or 'k<8;k++' not in dense:raise ValueError('cubature')
        previous=(previous[:previous.index('DHD bool meritDH')]+dense+
            f'constexpr int DR_STEPS={steps}; constexpr double DR_MERIT_CEILING={ceiling!r};\n'+
            Path('d6defect.cu').read_text()+previous[previous.index('DHK void enumerateDH'):])
    code='\n'.join([background(),Path('../o6axial.cuh').read_text(),
          '#define FDEV __device__ __noinline__',
          '__device__ double pow2sg(double x){return x*x;}',
          section(sign,'FDEV double screen6sg','__device__ double hseq6'),
          optical,
          previous[previous.index('DHD bool equalDH'):],
          atlas[atlas.index('extern "C" __global__ void atlas_finish'):]])
    old='''for(int block=t;block*L<n2;block+=128){
      int pair=block*L+(blockIdx.x+37*block+salt)%L;
      if(pair>=n2)continue;'''
    new='''int count=prefix[(n2+511)/512];
   for(int block=t;block*L<count;block+=128){
      int ix=block*L+(blockIdx.x+37*block+salt)%L;
      if(ix>=count)continue;
      int pair=packed[ix];'''
    key='int*slot,double*record,int*bad){'
    if code.count(old)!=1 or code.count(key)!=1:raise ValueError('pickDH layout')
    code=code.replace(old,new).replace(key,key[:-2]+',const int*prefix,const int*packed){')
    if prepack:
        assert band is not None
        # Keep the original sample test in enumerateDH as a cross-check.
        # Only its thread address changes. The catalogue ids, costs and
        # ordinal classes in pickDH are still the physical, uncompressed ones.
        line='int pair=start+k,i=pair/n,j=pair%n;'
        sig='double*cost,int*roots,int*ledger){'
        if code.count(line)!=1 or code.count(sig)!=1:raise ValueError('enumerateDH layout')
        code=code.replace(sig,sig[:-2]+',const int*scheduled){').replace(line,
                'int pair=scheduled[start+k],i=pair/n,j=pair%n;')
        code+=f'''
DHK void ticketDH(int n,const int*use,int*flag){{
    int pair=threadIdx.x+blockDim.x*blockIdx.x;
    if(pair>=n*n)return;
    unsigned x=(unsigned(pair)+{seed}u)*281131439u;
    x^=x>>15;x*=39686649u;x^=x>>16;
    flag[pair]=(use[pair/n]&&use[pair%n]&&x%{mod}u==0u)?0:-1;
}}
'''
    return cp.RawModule(code=code,backend='nvrtc',options=EXTRA_FLAGS)
class Axial:
    experiment=dict(groups='anchor, Petzval + F-C or F-d + C-d, matrix or finite',
        calibration='n_PFC n_FdCd min_condition relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
        fields='finite matrix abcd_error response_error focus_F_minus_C root roots crown_first rays min_normalized_shear'.split(),
        geometry_domain='positive d-line heights, centers >= 2 mm, gap >= 1e-6 mm',
        sampling='ordered compaction of valid pairs followed by shifted residue classes')
    @staticmethod
    def pick(n,L,j,seed,cost,roots,*args):
        size=n*n
        blocks=(size+511)//512
        prefix=alloc(blocks+1)
        packed=alloc(size)
        run('intervalsDH',blocks,128,size,roots,prefix)
        launch('prefixDH',(1,),1,blocks,prefix)
        run('compactDH',blocks,128,size,roots,prefix,packed)
        launch('pickDH',(L,2),128,n,L,j,seed,cost,roots,*args,prefix,packed)
    energy=False
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':return lib(cls.energy).get_function(key)
        return Split.get_function(key)
class Energy(Axial):
    energy=True
    experiment=dict(Axial.experiment,
        groups='anchor, fixed energy + F-C or matched F-d and C-d, matrix or finite',
        calibration='n_primary n_dual min_condition relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
        fields='finite matrix first_column_length_error response_error focus_F_minus_C root roots crown_first rays energy_excess'.split(),
        geometry_domain='d-line h1,h2>.02; t1 held at reference, t2 >=2 mm, gap >=1e-6 mm, total track held')
class Mixed(Axial):
    energy='mixed'
    experiment=dict(Axial.experiment,
        groups='anchor, primary K/T + energy and T1 or full K/T at F-d and C-d, matrix or finite',
        calibration='n_primary n_dual min_condition relative_recovery axial_lateral_error finite_identity W_Fd W_Cd'.split(),
        fields='finite matrix first_column_error KT_error focus_F_minus_C root roots crown_first rays normalized_discriminant'.split(),
        geometry_domain='d-line h1,h2>.02; A, f, t1 held; t2>=2 mm, gap>=1e-6 mm')
class Power(Mixed):
    experiment=dict(Mixed.experiment,
        fields='finite matrix AC_Petzval_error KT_error focus_F_minus_C root roots crown_first rays height_A'.split(),
        geometry_domain='d-line h1,h2,A>.02; f, Petzval, t1 held; t2>=2 mm, gap>=1e-6 mm')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib('power',cls.petzval,cls.thickness,getattr(cls,'expander',False)).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--check',action='store_true')
    p.add_argument('--scan',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--energy',action='store_true')
    group.add_argument('--mixed',action='store_true')
    group.add_argument('--power',action='store_true')
    p.add_argument('--petzval',type=float,default=1.)
    p.add_argument('--thickness',type=float,default=1.)
    p.add_argument('--prefer-expansion',action='store_true')
    a=p.parse_args()
    if not(.1<=a.thickness<=4 and -2<=a.petzval<=3):raise ValueError(a)
    if not a.power and (a.petzval!=1. or a.thickness!=1.):raise ValueError('Use --power')
    Power.expander=a.prefer_expansion
    if a.prefer_expansion:
        if not a.power:raise ValueError('Requires --power')
        import d6height
        d6height.COUNTS=d6height.COUNTS.copy()
        d6height.COUNTS[10]='transmitted_roots_A_gt_1'
        Power.experiment=dict(Power.experiment,sampling='prioritize A>1 on each compact stripe, fallback on empty stripes; ranking column 9 gives actual initial A. No A restriction in polish.')
    Power.petzval=a.petzval
    Power.thickness=a.thickness
    runjob(a,Power if a.power else Mixed if a.mixed else Energy if a.energy else Axial)
