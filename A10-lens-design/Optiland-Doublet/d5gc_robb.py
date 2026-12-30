"""Independent reconciliation of visible Buchdahl coefficients.

The primary source is US 4,790,637 Table I (quadratic fit, 0.574 um).
Rows are checked against the ratio and slope columns and the independent
1983 Table V transcription. No opticalglass values override patent data.
"""
import hashlib, json, re, subprocess, sys
from pathlib import Path
import numpy as np
URL='https://patents.google.com/patent/US4790637A/en'
SHA='94499329aa06ef20d02b5eb805533f44ac3cdfec959e50e4bbf9688210db1a6b'
ALL_SHA='e704200607983ee2f40dcf7224a934a008511830bb38e5790ae21ab77eab428e'
def raw(source=None,all_rows=False):
    if source:
        blob=Path(source).read_text()
    else:
        blob=subprocess.check_output(['curl','-fsSL','--retry','5','--retry-all-errors','--max-time','24',URL]).decode()
    part=re.search(r'<pre [^>]*>\s*TABLE I\s+.*?TABLE II\s+',blob,flags=re.S)[0]
    text=' '.join(part.split())
    cat=('SCHOTT ','CORN-F ','CHANCE ','HOYA ','OHARA ')if all_rows else ('SCHOTT ',)
    rows=[r.strip()for r in re.split(r'(?=\b(?:SCHOTT|CORN-F|CHANCE|OHARA|HOYA) )',text)if r.startswith(cat)]
    doc='\n'.join(rows)+'\n'
    check=hashlib.sha256(doc.encode()).hexdigest()
    assert check==(ALL_SHA if all_rows else SHA),(check,len(rows),rows[:1],rows[-1:])
    return rows
def floatf(x):
    return float(re.sub(r'([0-9])([+-][0-9]{2})$',r'\1e\2',x))
def split(row):
    # PSK50- has a dangle after the name, unlike an OCR-separated digit sign.
    row=re.sub(r'(?<!\S)- (?=[.\d])','-',row)
    return re.sub(r'(?<=\d)([+-]) (?=\d\d )',r'\1',row).split()
def parse(rows):
    accepted={};audit={};issues=[]
    for row in rows:
        _,k,r,base,e1,e2,a=split(row)
        k=k.rstrip('-')
        base=float(base);e1=floatf(e1);r=floatf(r);a=float(a)
        # The HTML OCR prints -117105-01 for BAF5. The sign and scale follow
        # independently from the eta1/eta2 and angle columns, both redundant.
        if k=='BAF5':
            assert e2=='-117105-01'
            e2='.117105-01'
        e2=floatf(e2)
        ratio=e1/e2
        angle=-90.+np.degrees(np.arctan2(e2,-e1))
        err=abs(ratio/r-1.)
        if not (err<=1.e-4 and abs(a-angle)<=1.e-4 and 1.2<base<2.2 and -.35<e1<-.03):
            issues.append(dict(key=k,r=r,calc_ratio=ratio,angle=a,calc_angle=angle))
            continue
        if k in accepted:raise ValueError('Repeated root '+k)
        accepted[k]=[base,e1*(base-1.),e2*(base-1.)]
        audit[k]=(err,abs(a-angle),a)
    assert all(s in accepted for s in ['SK2','BK7','FK54','KZFSN2'])
    info=dict(table=URL,sha256=SHA,rows=len(rows),passed=len(accepted),excluded=issues,
              max_ratio_relative=max(t[0]for t in audit.values()),max_angle_deg=max(t[1]for t in audit.values()),
              tabulated_example_delta_deg=abs(audit['FK54'][2]-audit['KZFSN2'][2]),
              repair='BAF5 sign and decimal inferred from eta1, ratio and slope. LASF15/PSK50 trailing hyphen removed.')
    labels=sorted(accepted)
    return labels,np.array([accepted[k]for k in labels]),info
def compare(labels,B,archived):
    names,N=archived;pos={name:k for k,name in enumerate(names)}
    left=np.array([j for j,k in enumerate(labels) if k in pos])
    right=[pos[labels[j]]for j in left]
    mask=np.sign(B[left,2])!=np.sign(N[right,2])
    def angle(a,keys):
        idx=[keys.index(k)for k in ['FK54','KZFSN2']]
        return abs(np.diff(np.degrees(np.arctan2(a[idx,2],-a[idx,1])))[0])
    mismatch=np.abs(B[left]-N[right])
    return dict(shared=len(left),other_sign=int(sum(mask)),names=[labels[j]for j in left[mask]],
                old_example_deg=angle(N,names),primary_example_deg=angle(B,labels),
                max_abs=mismatch.max(axis=0).tolist(),median_abs=np.median(mismatch,axis=0).tolist())
def order(rows):
    # Only the membership and reference order of the 14 public entries are
    # used. Ordering below is computed independently from patent coefficients.
    # The patent names CORN-F for Sovirel and distinguishes LAK014 from LAK14.
    ref=('SCHOTT:KZFSN2 CHANCE:697562 SCHOTT:LAK31 OHARA:LAK014 '
         'HOYA:LACL7 HOYA:LAC6 HOYA:LAC7 SCHOTT:K51 CORN-F:523594 '
         'CHANCE:641601 OHARA:LAK01 HOYA:LACL6 CORN-F:518603 OHARA:BALK3').split()
    key='SCHOTT:FK54'
    data={};errors=[]
    for row in rows:
        m=split(row)
        if len(m)!=7:continue
        c,k,ratio,base,e1,e2,angle=m
        if k=='BAF5'and c=='SCHOTT':e2='.117105-01'
        try:
            x,y,r=floatf(e1),floatf(e2),floatf(ratio)
            ang=-90.+np.degrees(np.arctan2(y,-x))
            if abs(float(angle)-ang)>1.e-4 or abs(x/y/r-1.)>1.e-4:continue
        except (ValueError,ZeroDivisionError):continue
        data[c+':'+k.rstrip('-')]=(x,ang)
    missing=[name for name in ref if name not in data]
    assert key in data and ref[0] in data,missing
    e,a=data[key]
    def forward(name):
        x,b=data[name]
        return x/(x-e),-e/(x-e),abs(a-b)
    obtained=sorted((name for name in ref if name in data),key=lambda name:forward(name)[0])
    shelf=[name for name,(x,b)in data.items()if abs(a-b)<=4. and e-x>.03]
    shelf.sort(key=lambda name:forward(name)[0])
    p,q,theta=forward(ref[0])
    x,b=data[ref[0]]
    assert max(abs(p-2.4900),abs(q+1.4900))<1.e-4
    assert abs(theta-3.36)<.01 and abs(p*e+q*x)<1.e-14
    hits=sum(i==j for i,j in zip(obtained,[n for n in ref if n in data]))
    return dict(reference='https://opg.optica.org/ao/abstract.cfm?uri=ao-24-12-1864',verified_rows=len(data),
       conditional_count=len(obtained),same_position=hits,pair_order=obtained,missing=missing,
       phiA=p,phiB=q,spread_deg=theta,angle_key=a+180.,angle_second=b+180.,
       empirical_delta03_candidates=len(shelf),shared=len(set(ref).intersection(shelf)),
       empirical_filtered_rank=shelf.index(ref[0])+1 if ref[0]in shelf else None)
def run():
    rows=raw(all_rows=True)
    labels,B,report=parse([r for r in rows if r.startswith('SCHOTT ')])
    report['order']=order(rows)
    print(report,flush=True)
    from d5gc_historic import table
    report['transcription']=compare(labels,B,table())
    print('table check',report['transcription'])
    Path('runs/d5gc_robb.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':run()
