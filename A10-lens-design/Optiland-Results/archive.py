"""Create a portable read-only snapshot of these experiments. No binaries or caches."""
import sys,hashlib,json,csv,io,re
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED,ZipInfo
from verify import compare,check,sha,CHALLENGES
from assemble import SOURCES
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXT={'.cu','.cpp','.py','.md','.sh','.txt','.csv','.json','.npz','.log','.err','.svg','.png','.sha256'}
def safe(p):
 return p.is_file() and not p.is_symlink() and not any(x.startswith('.')or x=='__pycache__'for x in p.relative_to(ROOT).parts) and (p.suffix in EXT or p.name in ('SHA256SUMS','LICENSE'))
def deliverables(kit):
 for directory in SOURCES.values():
  for p in sorted((ROOT/directory).rglob('*')):
   if safe(p) and not p.name.startswith(('preview_check','optics_preview','research_archive','research_preflight','research_extract')):
    yield p
 for p in sorted(HERE.iterdir()):
  if p.suffix in ('.cpp','.md','.py','.json') and safe(p):yield p
 versions = list(dict.fromkeys(['Optiland-verified-04','Optiland-verified-05','Optiland-verified-06','Optiland-verified-07', kit]))
 for directory in [HERE/'snapshots']+[HERE/v for v in versions]:
  for p in sorted(directory.rglob('*')):
   if safe(p):yield p
 for p in sorted((HERE/'runs').iterdir()):
  if safe(p) and p.suffix in ('.json','.log','.csv') and not p.name.startswith(('kit','section.log','trial','archive')):yield p
 for v in versions:
  for p in [HERE/(v+'.zip'),HERE/(v+'.zip.sha256')]:
   if p.is_file():yield p
 for path in ['Optiland-RMS/Optiland-RMS.zip','Optiland-RMS/round2/Optiland-RMS-round2.zip']:
  p=ROOT/path
  if not p.is_file():continue
  with ZipFile(p)as z:
   check(z.testzip()is None,str(p.name))
   for name in z.namelist():
    if Path(name).suffix in ['.cpp','.py','.cu','.sh','.md','.csv','.json','.txt','.log']:
     check(str(Path.home()).encode() not in z.read(name),'local path in legacy file '+name)
  yield p
def clean(p):
 data=p.read_bytes()
 if p.suffix in ('.log','.err'):
  for path,prefix in [(ROOT,b'<project>'),(Path.home(),b'<user>')]:
   data=data.replace(str(path).encode(),prefix)
  data=re.sub(rb'/(dev/shm|tmp)/optiland[-.a-zA-Z0-9]+',b'<runtime>',data)
 check(str(Path.home()).encode() not in data,'local path in '+p.name)
 return data
def verify_archive(file,kit):
 with ZipFile(file)as z:
  check(z.testzip()is None,'bad CRC')
  names=z.namelist()
  check(len(names)==len(set(names)),'duplicate member')
  check(all(not n.startswith('/') and '..' not in Path(n).parts and chr(92) not in n for n in names),'unsafe ZIP path')
  check({'Optiland-Results/enclose.cpp','Optiland-Results/README.md','Optiland-Results/REPRODUCE.md','Optiland-Results/research_check.py'} <= set(names),'missing research files')
  import posixpath
  for name in names:
   if not name.endswith('.md'):continue
   for link in re.findall(r'\]\(([^\)]+)\)',z.read(name).decode()):
    if '://' in link or link.startswith('#'):continue
    target=posixpath.normpath(posixpath.join(posixpath.dirname(name),link.split('#')[0]))
    check(target in names or any(p.startswith(target+'/') for p in names),'broken link '+name+' -> '+link)
  records={}
  for line in z.read('SHA256SUMS').decode().splitlines():
   h,n=line.split('  ',1);records[n]=h
   check(sha(z.read(n))==h,'checksum '+n)
  check(set(records)==set(names)-{'SHA256SUMS'},'manifest coverage')
  prefix='Optiland-Results/'+kit
  scores=list(csv.DictReader(io.StringIO(z.read(prefix+'/scores.csv').decode())))
  check([row['challenge']for row in scores]==list(CHALLENGES),'challenge set')
  with ZipFile(io.BytesIO(z.read(prefix+'.zip')))as k:
   check(k.testzip()is None,'kit CRC')
   for member in k.namelist():
    check(z.read(prefix+'/'+member)==k.read(member),'kit '+member)
  for row in scores:
   c=row['challenge'];lens=z.read(prefix+'/submit/'+c+'.optiland.json');report=z.read(prefix+'/reports/'+c+'.report.json')
   model=SOURCES[c]+'/models/'+row['candidate']
   check(lens==z.read(model+'.optiland.json')and report==z.read(model+'.report.json'),'source mismatch '+c)
   val,n,digest=compare(c,lens,report)
   check(val==float(row['local_score']) and digest==row['sha256'],'score '+c)
   print(c,val,n,digest,flush=True)
  return len(records)
def build(kit,label):
 if not re.fullmatch('Optiland-verified-[0-9]+',kit)or not re.fullmatch('[a-z0-9-]+',label):raise ValueError('label')
 target=HERE/('Optiland-research-'+label+'.zip')
 tmp=target.with_suffix('.part')
 records={}
 with ZipFile(tmp,'w')as z:
  def write(n,b):
   info=ZipInfo(n,(2026,12,27,0,0,0))
   info.external_attr=(0o100755 if n.endswith('.sh')else 0o100644)<<16
   algo=ZIP_STORED if n.endswith(('.zip','.png'))else ZIP_DEFLATED
   z.writestr(info,b,compress_type=algo,compresslevel=2 if algo==ZIP_DEFLATED else None)
   records[n]=sha(b)
  for p in deliverables(kit):
   name=p.relative_to(ROOT).as_posix()
   write(name,clean(p))
  intro='# Optiland 三题研究记录\n\n打开 [总览](Optiland-Results/README.md) 查看方法和结果。手动提交的三个镜头在 [submit](Optiland-Results/'+kit+'/submit) 下。网站每题只需其中一个 .optiland.json 文件。所有成绩为本机复评记录。\n\n在此目录可运行以下命令。\n\n```bash\nsha256sum -c SHA256SUMS\npython3 Optiland-Results/'+kit+'/verify.py\n```\n'
  write('README.md',intro.encode())
  write('SHA256SUMS',''.join(v+'  '+n+'\n'for n,v in sorted(records.items())).encode())
 n=verify_archive(tmp,kit)
 digest=sha(tmp.read_bytes())
 if target.is_file() and sha(target.read_bytes())!=digest:raise ValueError('frozen archive already exists, use a new label')
 tmp.replace(target)
 line=digest+'  '+target.name+'\n'
 target.with_suffix('.zip.sha256').write_text(line)
 print('verified',n,'records,',target.stat().st_size,'bytes',line.strip())
if __name__=='__main__':build(*sys.argv[1:])

