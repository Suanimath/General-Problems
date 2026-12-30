"""Bind a dense W6 disk report, catalog and edge witnesses to one prescription."""
from pathlib import Path

from .optics import cp, dump, require, pulse
from .contrast import _report
from .clearance import _shared
from .rays import _observe, summarize

COLUMNS='surface colour field_deg pupil_deg normalized_radius height_mm clear_mm margin_mm improvement_vs_seed_mm improvement_vs_dense_mm'
SUMMARY='min_nonstop_margin_mm surface max_increment_mm max_missed_by_search_mm'
CATALOG=('glass.json','runs/bulk_power.json','excluded.json')


def edge_row(report,edges,*,legacy=False):
    digest=report.get('lens_sha256')
    if digest:
        matches=[r for r in edges['rows'] if r.get('lens_sha256')==digest]
    elif legacy:
        matches=[r for r in edges['rows'] if not r.get('lens_sha256') and
                 Path(r['source']).resolve()==Path(report['input']).resolve()]
    else:
        raise ValueError('missing on-disk lens fingerprint')
    if len(matches)!=1:raise ValueError('expected a unique corresponding edge row')
    row=matches[0]
    if digest and (not report.get('catalog_sha256') or
                   row.get('catalog_sha256')!=report['catalog_sha256']):
        raise ValueError('W6 catalog mismatch')
    return row


def _array(values,shape):
    a=cp.asarray(values,cp.float64)
    if a.shape!=shape:raise ValueError(f'expected scalar report fields in shape {shape}')
    require(cp.isfinite(a),'nonfinite report values')
    return a


def dense(lens,plan,digest,cat_hash,report):
    if (report.get('input_kind')!='disk_lens' or report.get('lens_sha256')!=digest
            or report.get('catalog_sha256')!=cat_hash):
        raise ValueError('require matching on-disk lens and exact catalog bytes')
    if report.get('engine')!='w6audit FP64 CUDA direct linear autocorrelation' or \
            report.get('official_judge') is not False:
        raise ValueError('expected W6 independent GPU report')
    if report['glass']!=[x for x in lens.names if x is not None]:
        raise ValueError('glass sequence mismatch')
    n=len(lens.names)
    if not 2<=n<=17:raise ValueError('unexpected W6 surface count')
    a,b=_report(report)
    heights=_array(report['ray_heights'],(n,))
    margins=_array(report['radial_margin'],(n,))
    mechanical=_array(report['mechanical_radius'],(n,))
    measured,_=_shared(lens.declared,lens.names)
    require((heights>=0.)&(margins>=-1.e-9)&(lens.declared>0.)
            &(cp.abs(heights+margins-lens.declared)<1.e-10)
            &(cp.abs(mechanical-measured)<1.e-10),'radial data mismatch')
    m=report['mechanical']
    values=_array([m[k] for k in ('stop_surface','stop_radius','efl','epd','f_number')],(5,))
    A=plan.before[lens.stop,1,0,0]
    C=plan.total[1,1,0]
    require((cp.abs(A)>1.e-12)&(C<0.),'invalid pupil or objective power')
    epd=2.*lens.radius/cp.abs(A)
    require((values[0]==lens.stop)&(cp.abs(values[1]-lens.radius)<1.e-11)
            &(cp.abs(values[2]+1./C)<1.e-9)&(cp.abs(values[3]-epd)<1.e-9)
            &(cp.abs(values[4]+1./(C*epd))<1.e-9),'first order prescription mismatch')
    non=cp.arange(n)!=lens.stop
    info=report['rays']
    slack=_array([info['min_nonstop_margin'],info['margin_surface'],info['total']],(3,))
    require((cp.abs(slack[0]-margins[non].min())<1.e-10)&(slack[2]>0.)&
            cp.any(non&(cp.arange(n)==slack[1])&(cp.abs(margins-slack[0])<1.e-10)),
            'dense clearance witness mismatch')
    if report.get('cufft_crosscheck') is not None:
        for size,state in zip(('256','512'),(a,b)):
            fft=report['cufft_crosscheck'][size]
            v=_array([fft[k] for k in ('fft_score','fft_minus_direct','max_complex_otf_delta',
                         'max_mtf_delta','max_throughput_delta','passed')],(6,))
            require((v[5]==1.)&(cp.abs(v[0]-state[3]-v[1])<1.e-12)
                    &(cp.abs(v[1])<1.e-10)&(v[2:5]>=0.).all()&(v[2:5]<1.e-11).all(),
                    'FFT evidence conflicts with direct OTF')
    return heights,dict(score256=dump(a[3]),score512=dump(b[3]),lens_sha256=digest,
                        catalog_sha256=cat_hash,fft_present=report.get('cufft_crosscheck') is not None),(a,b)


def bind(lens,plan,digest,cat_hash,report,edges):
    """Re-aim the per-face witnesses only. This does not recompute W6 wave optics."""
    heights,out,_=dense(lens,plan,digest,cat_hash,report)
    if (edges.get('fields')!=COLUMNS or edges.get('summary')!=SUMMARY or
            edges.get('count')!='ray_calls failure_count' or edges.get('official') is not False):
        raise ValueError('unknown W6 edge schema')
    row=edge_row(report,edges)
    if row.get('accepted') is not True:raise ValueError('failed edge search')
    n=len(lens.rows)
    f=_array(row['faces'],(n,10))
    stats=_array(row['stats'],(4,))
    count=_array(row['counts'],(2,))
    idx=cp.arange(n)
    non=idx!=lens.stop
    require((f[:,0]==idx)&(f[:,1]>=0.)&(f[:,1]<=2.)&(cp.floor(f[:,1])==f[:,1])
            &(f[:,2]>=0.)&(f[:,2]<=30.)&(cp.abs(f[:,3])<=90.+1.e-12)
            &(f[:,4]>=0.)&(f[:,4]<=1.)&(f[:,5]>0.)
            &(cp.abs(f[:,6]-lens.declared)<1.e-10)
            &(cp.abs(f[:,6]-f[:,5]-f[:,7])<1.e-10)
            &(f[:,7]>=-1.e-9)&(f[:,8]>=-1.e-12),'invalid edge witness')
    # Dense wave propagation may increase the audit heights beyond those
    # measured by the geometry-only pass in w6clear. Equality is not required.
    require((f[:,5]-f[:,9]<=heights+1.e-9)&(f[:,5]-f[:,9]>=0.),
            'inconsistent geometry-only heights')
    require((stats[0]>0.)&(stats[3]<1.e-6)&(count[0]>0.)&(count[1]==0.)
            &(cp.abs(stats[0]-f[non,7].min())<1.e-10)
            &cp.any(non&(idx==stats[1])&(cp.abs(f[:,7]-stats[0])<1.e-10))
            &(cp.abs(stats[2]-f[:,9].max())<1.e-10)
            &(cp.abs(stats[3]-cp.maximum(0.,-f[:,9].min()))<1.e-10),
            'edge search summary disagrees with witnesses')
    t=cp.deg2rad(f[:,3])
    seeds=cp.column_stack((f[:,2],f[:,4]*cp.cos(t),f[:,4]*cp.sin(t)))
    obs,log=_observe(lens.rows,seeds,lens.stop,plan.before[lens.stop],None,True,False)
    rays=summarize(obs,True)
    if not rays['all_arrived'] or not rays['residuals_within_guard']:
        raise ValueError('edge replay failed physical ray checks')
    hit=log[idx,f[:,1].astype(cp.int32),idx]
    error=cp.abs(cp.hypot(hit[:,1],hit[:,2])-f[:,5])
    require((error<=2.e-9)&(hit[:,0]==1.),'edge height replay mismatch')
    pulse()
    out.update(witness_input_field_uv=dump(seeds),witness_line_indices=dump(f[:,1]),
               replay_error_mm=dump(error),worst_error_mm=dump(error.max()),
               minimum_nonstop_margin_mm=dump(stats[0]),limiting_surface=dump(stats[1]),
               replay=rays,scope='Matching bytes and sampled witnesses only. No proof of an exhaustive rim search.')
    return out
