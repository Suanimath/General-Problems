"""Pack source and frozen results, validate local links and every archive entry."""
import hashlib
import re
from pathlib import Path
from r2_scope import covered,previous
from zipfile import ZipFile,ZIP_DEFLATED
import json
import sys


def digest(data):return hashlib.sha256(data).hexdigest()


def payload(path):
    if path==Path('README.md') and Path('Optiland-Doublet.zip').exists():
        # The live repository header also tracks later work outside R2.
        with ZipFile('Optiland-Doublet.zip')as archive:
            data=archive.read('Optiland-Doublet/README.md')
        assert digest(data)==previous()['README.md']
        header='**第二轮复核文件**见 [第二轮研究](SECOND.md) 与 [r2edge](models/r2edge.optiland.json)。下文为首轮历史存档。\n\n'
        return header.encode()+data
    return path.read_bytes()


def files():
    out=set()
    for g in ('*.py','*.md','*.cpp','*.cu','*.json',
              'models/*.json','models/*.npz','runs/*.csv','runs/*.json',
              'runs/*.png','runs/*.svg','runs/*.log'):
        out.update(Path().glob(g))
    skipped={'local.py','runs/aseed.log','runs/plane.log','runs/packed.csv',
             'runs/zipcheck.log','runs/r2_check.log','runs/r2_profiles.log',
             'runs/r2_path.log','runs/r2_tight.log','runs/r2_fcpilot.log',
             'runs/r2_qualify.log','runs/r2_catalog.log'}
    for path in sorted(out):
        if not covered(path):continue
        if path.as_posix() in skipped or not path.stat().st_size:continue
        if path.name.startswith(('r2_bundle','r2_publish'))and path.parent==Path('runs'):continue
        if path.suffix=='.log' and 'Traceback (most recent call last)'in path.read_text():continue
        yield path


def validate(paths):
    for f in paths:
        if f.suffix=='.md':
            prose=re.sub(r'\$\$.*?\$\$','',payload(f).decode(),flags=re.DOTALL)
            prose=re.sub(r'\$[^\n$]*\$','',prose)
            for uri in re.findall(r'\]\(([^\)]+)\)',prose):
                if uri.startswith(('https://','http://','#')):continue
                assert Path(uri.split('#')[0])in paths,(f,uri)
        elif f.suffix in ('.json','.log','.csv'):
            data=f.read_text()
            assert all(s not in data for s in ('/home/','/dev/shm/','/tmp/')),f
            if f.suffix=='.json':json.loads(data)
    report=json.loads(Path('runs/r2_validation.json').read_text())
    assert report['samples_identical']and report['absolute_improvement']>0.
    for item in report['validated']:
        key=item['name']
        assert Path('models/'+key+'.optiland.json')in paths
        assert Path('runs/independent_'+key+'.json')in paths
    assert digest(Path('models/r2edge.optiland.json').read_bytes())==report['new_sha256']
    assert digest(Path('models/plane.optiland.json').read_bytes())==report['old_sha256']
    assert digest(Path('models/plane.optiland.json').read_bytes())=='f49349690692cc47e73f3220aaa6d77e3abe5db9128e9a442003083f0fca45d9'
    print("validated",len(paths),"files and",len(report['validated']),"round two lenses")


def pack(dst):
    paths=list(files())
    validate(paths)
    if dst is None:return
    prefix="Optiland-Doublet/"
    temp=dst.with_suffix('.partial.tmp')
    manifest=[]
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=4) as archive:
        for f in paths:
            blob=payload(f)
            manifest.append(digest(blob)+'  '+f.as_posix()+'\n')
            archive.writestr(prefix+f.as_posix(),blob)
        archive.writestr(prefix+'SHA256SUMS',''.join(manifest).encode())
    with ZipFile(temp) as z:
        assert z.testzip()is None
        rows=z.read(prefix+'SHA256SUMS').decode().splitlines()
        assert len(rows)+1==len(z.namelist())==len(paths)+1
        for row in rows:
            expected,filename=row.split('  ',1)
            assert digest(z.read(prefix+filename))==expected
    temp.replace(dst)
    print(dst,'bytes',dst.stat().st_size,'sha256',digest(dst.read_bytes()))


if __name__=='__main__':
    pack(None if sys.argv[1:]==['check']else Path('Optiland-Doublet-R2.zip'))
