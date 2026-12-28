"""Audit Rubin-family attenuation alternatives with identical true dispersion.

If the eighth glass is the green variant this is a two-tint control, not
the primary single-neutral-filter high-transmission submission.
"""
from x4contact import *
from optical import mtf

def compare(src,dst,kind='clear'):
    assert src.startswith(('x4','s4')) and dst.startswith(('x4','s4'))
    assert not Path('models/'+dst+'.json').exists()
    z,ids=load(src)
    cfg=json.load(open('models/'+src+'.json'))
    assert ids[2]==grey and cfg['joint'] and cfg['slot']==13
    assert kind in ('clear','lowiron','green')
    mat=names.index('MISC:Rubin-'+kind)
    assert np.array_equal(G[mat],G[ids[7]])
    old=ids.copy();ids[7]=mat
    args=np.r_[z,cfg['efl'],cfg['fno']]
    s0,j0,R0=joint(args,old);s1,j1,R1=joint(args,ids)
    assert np.array_equal(s0[:,:5],s1[:,:5]) and j0==j1 and R0==R1
    d=mtf((s1,j1,R1),256)
    save(dst,z,ids,13,cfg['efl'],cfg['fno'],joint=True,contact_after_element=3,
        predicted=d['score'][0],gap=cfg['gap'],margin=cfg['margin'],
        cap_limit=cfg['cap_limit'],dlimit=cfg['dlimit'])
    info=dict(source=src,name=names[mat],mtf=d,T_min=float(np.min(d['absorption_only_transmission'])))
    Path('runs/'+dst+'_release.json').write_text(json.dumps(info,indent=1)+'\n')
    print('change',dst,info['name'],d['score'][0],info['T_min'],flush=True)
if __name__=='__main__':compare(*sys.argv[1:])
