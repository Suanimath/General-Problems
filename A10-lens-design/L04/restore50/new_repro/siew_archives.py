"""Optional. Reproduce the published Siew catalogue exactly inside .work.

Read only the two text AGFs and validate the ZMX identity. The archive reader
is an external package, verified against its PyPI digest, used without install.
No archive file is executed. Do not redistribute the optical data here.
"""
from pathlib import Path
import sys,subprocess,json,hashlib
base=Path(__file__).resolve().parent
root=base/'.work'
data=root/'siew'
data.mkdir(parents=True,exist_ok=True)
def get(url,limit=240000):
    assert url.startswith(('https://api.figshare.com/', 'https://ndownloader.figshare.com/',
                           'https://files.pythonhosted.org/','https://pypi.org/'))
    return subprocess.check_output(['curl','--fail','--silent','--show-error','--location',
             '--retry','3','--retry-all-errors','--retry-delay','1','--max-filesize',str(limit),
             '--max-time','23',url])
sha=lambda r:hashlib.sha256(r).hexdigest()
pkg=root/'zmxtools.whl'
expected='bc4f63e986bc22315c0dac1f34064dbdcf8f44fb401b03e2b6ca5c6318c4bea9'
if not pkg.exists():
    item=json.loads(get('https://pypi.org/pypi/zmxtools/0.1.5/json'))
    resource=next(t for t in item['urls'] if t['filename'].endswith('.whl'))
    assert resource['digests']['sha256']==expected
    r=get(resource['url'],100000)
    assert sha(r)==expected
    pkg.write_bytes(r)
assert sha(pkg.read_bytes())==expected
sys.path.insert(0,str(pkg))
from zmxtools.zar import read
rows=[]
for i,key in ((4052238,'start'),(4052241,'finish'),(4052244,'optimized')):
    z=data/(key+'.zar')
    info=data/('zar_meta.json' if key=='start' else 'zar_meta_'+key+'.json')
    if not info.exists():info.write_bytes(get('https://api.figshare.com/v2/articles/'+str(i)))
    d=json.loads(info.read_text())
    assert d['authors'][0]['full_name']=='Ronian Siew'
    f,=d['files']
    assert f['name'].lower().endswith('.zar') and f['size']<500000
    for url in ('https://api.figshare.com/v2/file/download/'+str(f['id']),f['download_url']):
        if z.exists():break
        try:r=get(url,500000)
        except subprocess.CalledProcessError:continue
        if len(r)==f['size'] and hashlib.md5(r,usedforsecurity=False).hexdigest()==f['computed_md5']:
            z.write_bytes(r)
    r=z.read_bytes()
    assert len(r)==f['size'] and hashlib.md5(r,usedforsecurity=False).hexdigest()==f['computed_md5']
    inner={}
    for member in read(z):
        if member.file_name.upper().endswith(('.ZMX','.AGF')):
            inner[member.file_name]=sha(member.unpacked_contents)
    zmx,=[v for k,v in inner.items() if k.upper().endswith('.ZMX')]
    row=dict(doi=d['doi'],url=d['url_public_html'],file=key+'.zar',sha256=sha(r),bytes=len(r),inner=inner,
             same_ZMX_binary=zmx==sha((data/(key+'.zmx')).read_bytes()))
    print(row,flush=True)
    rows.append(row)
    path=base/'runs/siew_archives.json'
    path.write_text(json.dumps(rows,indent=2)+'\n')
