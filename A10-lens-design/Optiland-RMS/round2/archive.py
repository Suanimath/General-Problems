"""Build a portable round-two record, excluding binaries, caches and machine-specific libraries."""
from pathlib import Path
import hashlib,zipfile,sys,json
base=Path(__file__).resolve().parent
path=Path(sys.argv[1]) if len(sys.argv)>1 else base/'Optiland-RMS-round2.zip'
assert path.suffix=='.zip'
files={}
for f in base.rglob('*'):
 if not f.is_file() or f.name.startswith('.') or '__pycache__' in f.parts:continue
 if f.suffix not in {'.cpp','.cu','.py','.md','.json','.npz','.sh','.csv','.log'}:continue
 files['round2/'+f.relative_to(base).as_posix()]=f
for f in [*(base.parent/'starts').glob('*.json'),*base.parent.glob('*.json')]:
 if f.name.endswith(('.report.json','.optiland.json')) and not f.name.startswith('best.'):continue
 files[f.relative_to(base.parent).as_posix()]=f
def sha(data):return hashlib.sha256(data).hexdigest()
lines=[]
with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=4)as out:
 for name,p in sorted(files.items()):
  data=p.read_bytes()
  if name.endswith('.log'):
   data=data.replace(str(base).encode(),b'<round2>').replace(str(base.parent).encode(),b'<workdir>')
  assert (str(Path.home())+'/').encode() not in data, name
  lines.append(sha(data)+'  '+name+'\n')
  out.writestr(name,data)
 out.writestr('SHA256SUMS',''.join(lines))
 out.writestr('README.txt','Start with round2/README.md. The recommended submission file is round2/models/bassarab.optiland.json.\n')
with zipfile.ZipFile(path)as z:
 assert z.testzip() is None
 for line in z.read('SHA256SUMS').decode().splitlines():
  h,name=line.split('  ',1);assert sha(z.read(name))==h
 for key,d in json.loads(z.read('round2/verified.json')).items():
  assert sha(z.read('round2/'+d['file']))==d['sha256']
  assert json.loads(z.read('round2/models/'+key+'.report.json'))==json.loads(z.read('round2/runs/rel_'+key+'.json'))
print('Verified',len(lines),'files, bytes',path.stat().st_size,'SHA256',sha(path.read_bytes()))
