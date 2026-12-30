"""Get the author's three small, public ZMX prescriptions or corresponding text reports from Figshare."""
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'.work'/'siew';base.mkdir(parents=True,exist_ok=True)
rows=[]
def get(url):
    assert url.startswith(('https://api.figshare.com/','https://ndownloader.figshare.com/','https://figshare.com/ndownloader/'))
    return subprocess.check_output(['curl','--http1.1','--retry','2','--retry-all-errors','--retry-delay','1','--fail','--silent','--show-error','--location','--max-time','25',
                                    '--max-filesize','150000',url])
ext='txt' if '--text' in sys.argv else 'zmx'
ids=(3754038,3754431,3754701) if ext=='txt' else (3753969,3753981,3753987)
for i,key in zip(ids,('start','finish','optimized')):
    out=base/(key+'.'+ext)
    cached=base/(key+'.'+ext+'.json' if ext=='txt' else key+'.json')
    if not cached.exists():
        cached.write_bytes(get('https://api.figshare.com/v2/articles/'+str(i)))
    data=json.loads(cached.read_text())
    assert data['authors'][0]['full_name']=='Ronian Siew'
    f,=data['files']
    assert f['name'].lower().endswith('.'+ext) and f['size']<150000
    if not out.exists():
        try: content=get(f['download_url'])
        except subprocess.CalledProcessError:
            content=get('https://figshare.com/ndownloader/files/'+str(f['id']))
        out.write_bytes(content)
    content=out.read_bytes()
    assert len(content)==f['size']
    assert hashlib.md5(content,usedforsecurity=False).hexdigest()==f['computed_md5']
    row=dict(name=f['name'],doi=data['doi'],ref=data['url_public_html'],local=out.name,bytes=f['size'],
             sha256=hashlib.sha256(content).hexdigest())
    print(row,flush=True)
    rows.append(row)
(root/'runs'/('siew_text.json' if ext=='txt' else 'siew_sources.json')).write_text(json.dumps(rows,indent=2)+'\n')
