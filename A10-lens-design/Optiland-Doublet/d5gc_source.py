"""Verify the unchanged Optiland package, catalog identity and stable docs.

The official software and the historic dispersion-coefficient table are
inputs, not vendored. Store checksums and derived statistics only.
"""
from pathlib import Path
import ast, hashlib, html, inspect, json, os, re, site, subprocess, sys, time
import numpy as np
import scipy
import optiland
from optiland.optimization.optimizer.scipy.glass_expert import GlassExpert
from optiland.materials import Material, get_nd_vd
from r2_extended import extend
extend()
from base import unique, names, G, load

PIN = '61f096bbf038b29a19681aabda5a061bf839b40c'
DOCS = 'https://optiland.readthedocs.io/en/stable/_modules/optimization/optimizer/scipy/glass_expert.html'
CODE = 'optimization/optimizer/scipy/glass_expert.py'
PIN_SHA = '070edbce2b417cc64190c29bfe454c7792631519ea369cf6e75fd7eee2437e05'
root = Path(optiland.__file__).parent
short = lambda i: names[i].split(':', 1)[-1]
digest = lambda b: hashlib.sha256(b).hexdigest()
def fetch(url):
    return subprocess.check_output(['curl', '-sSfL', '--max-time','30', '--retry','3', url])
def normalized(src):
    return digest(ast.dump(ast.parse(src)).encode())
def audit_code(check_web):
    regular = next(Path(p)/'optiland' for p in site.getsitepackages() if (Path(p)/'optiland'/CODE).exists())
    targets = [CODE, 'optimization/optimizer/scipy/base.py', 'materials/material_utils.py']
    files = {name: {k:digest((p/name).read_bytes())for k,p in [('active',root),('site',regular)]}for name in targets}
    assert files[CODE]['active']==PIN_SHA
    src=(root/CODE).read_text()
    doc=dict(url=DOCS,active_ast_sha256=normalized(src))
    prior=Path('runs/d5gc_source.log')
    if check_web and prior.exists():
        raw=prior.read_text().splitlines()
        if raw and raw[0].startswith('audit '):
            cached=ast.literal_eval(raw[0][6:])
            if cached.get('same_ast') and cached.get('active_ast_sha256')==doc['active_ast_sha256']:
                doc=dict(cached,original_lookup=str(prior))
                check_web=False
    if check_web:
        try:
            page=fetch(DOCS).decode()
            blob=page.split('<pre>',1)[1].split('</pre>',1)[0]
            decoded=html.unescape(re.sub(r'<[^>]*>', '', blob)).replace('[docs]','')
            doc['website_ast_sha256']=normalized(decoded)
            doc['same_ast']=doc['website_ast_sha256']==doc['active_ast_sha256']
            doc['title']=html.unescape(page.split('<title>')[1].split('</title>')[0])
        except Exception as exc:
            doc['error']=str(exc)
    print('audit',doc,flush=True)
    out=dict(pin=PIN, files=files, web=doc, versions=dict(
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
        data=digest(Path('glass.json').read_bytes()), exclusions=digest(Path('excluded.json').read_bytes()),
        extension=digest(Path('runs/r2_qualify.json').read_bytes()))
    from prescription import WAVELENGTHS_UM
    out['wavelengths_um']=list(WAVELENGTHS_UM)
    assert inspect.getfile(GlassExpert)==str(root/CODE)
    return out
def catalogue(tag='d5gc_source'):
    start=time.process_time()
    folder=Path('runs/'+tag+'_parts')
    folder.mkdir(exist_ok=True)
    checksum=digest(Path(__file__).read_bytes()+Path('glass.json').read_bytes()+Path('excluded.json').read_bytes()+Path('runs/r2_qualify.json').read_bytes())
    already=0.
    selected=[]; omitted=[]; table={}; buckets={}
    for i in unique:buckets.setdefault(short(i),[]).append(int(i))
    for j,(k,seq) in enumerate(sorted(buckets.items())):
        fp=folder/('p%04d.json'%(j//48))
        if j%48==0:
            cached=fp.exists()
            if cached:
                doc=json.loads(fp.read_bytes())
                assert doc['source']==checksum
                selected+=doc['selected'];omitted+=doc['omitted'];table.update(doc['table'])
                already+=doc['cpu_s']
            else:
                init=time.process_time()
                sn=len(selected);on=len(omitted)
        if cached:continue
        try:
            m=Material(k)
            matches=[i for i in seq if np.max(abs(G[i]-m.n(np.array([.4861327,.5875618,.6562725]))))<5.e-13]
            if len(matches)!=1:raise ValueError('name/spectrum mismatch')
            pair=get_nd_vd(k)
            if not (1.2 < float(pair[0]) < 2.25 and 0 < float(pair[1]) < 180): raise ValueError('missing catalog nd/Vd')
        except Exception as exc:
            omitted += [[names[i],str(exc)[:120]]for i in seq]
        else:
            keep=matches[0]
            selected.append(keep)
            omitted += [[names[i],'name collision'] for i in seq if i!=keep]
            table[k]=list(map(float,pair))
        if j%48==47 or j+1==len(buckets):
            payload=dict(source=checksum,selected=selected[sn:],omitted=omitted[on:],
                table={short(i):table[short(i)]for i in selected[sn:]},cpu_s=time.process_time()-init)
            temp=fp.with_suffix('.tmp')
            temp.write_text(json.dumps(payload,allow_nan=False));temp.replace(fp)
            print('catalog progress',j+1,len(buckets),len(selected),flush=True)
    assert len(selected)+len(omitted)==len(unique)
    for key in ['r3fit90172','r3fit90103','d5_bestApex']:
        for i in load(key)[1]:
            assert i in selected,(key,names[i],[(k,v) for k,v in omitted if k==names[i]])
    out=dict(available=len(unique), kept=len(selected), excluded=omitted, indices=selected, ndvd=table,
             cpu_s=time.process_time()-start+already)
    print('catalog',len(unique),len(selected),'seconds',out['cpu_s'])
    return out
def run(tag='d5gc_source',check_web='1'):
    out=audit_code(int(check_web))
    out['catalog']=catalogue(tag)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
