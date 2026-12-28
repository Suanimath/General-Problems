"""Archive the doublet work plus the submission context at normal relative paths.

Use 'inspect' to audit inputs only, 'release' to build and verify, 'verify'
to re-verify the zip separately. Run while experiment outputs are quiescent.
"""
from pathlib import Path,PurePosixPath
from hashlib import sha256
import re,sys,json,posixpath,io,zipfile
from collections import Counter
from urllib.parse import unquote


ROOT=Path(__file__).resolve().parent
HERE=ROOT.parent
RESULT=HERE/'Optiland-Results'
DEST=ROOT/'Optiland-Doublet-R3.zip'
CHUNK=1<<20
BINARY={'.npz','.zip','.png'}
PRIVATE=('/home/','/dev/shm/','/mnt/data512/','/Users/','C:\\Users\\','/var/tmp/','/tmp/')
BADLOG=('Traceback (most recent call last)','resource or time guard','ModuleNotFoundError:')
SUBMIT='1fb5cdb7f920aa8c61d3d9ac45e09a6b069482063b32be89841bb286d686a350'
BEST='37b5da8ba867b9bde4f8ec511adca978fb7e02552c348443956826a29438ed97'
LIMIT='8c8007ae5a26a7363d79c15f1a5d8a796a7ef2663aa974d746f668d35038c77b'


def digest(p):
    h=sha256()
    with p.open('rb')as f:
        while b:=f.read(CHUNK):h.update(b)
    return h.hexdigest()


def allowed():
    for tag in ('*.py','*.md','*.cpp','*.cu','*.json','models/*.json','models/*.npz',
                'runs/*.csv','runs/*.json','runs/*.npz','runs/*.log','runs/*.png','runs/*.svg',
                'runs/r3cold_source.zip','runs/r3pupil_source.zip','runs/r3joint_source.zip',
                'runs/r3ascend_source.zip','runs/r3spectrum_source.zip','runs/r3compact_source.zip',
                'runs/r3eight_source.zip'):
        for f in ROOT.glob(tag):
            if f.parent.name=='runs':
                if f.name.startswith(('r3part','r3alt_','r2_bundle','r2_publish','r3bundle','r3zip',
                                      'zipcheck','r3bak','r3intermediate')):continue
            yield f
    for tag in ('SUBMITTED.md','Optiland-submit-08.zip','Optiland-submit-08/*.json',
                'snapshots/20261227T*.json','snapshots/20261228T*.json','runs/r3focus_enclosure*.json','snapshot.py',
                'runs/r3limit_enclosure*.json','enclosure.py','enclose.cpp','chief.py','assemble.py','verify.py'):
        yield from RESULT.glob(tag)


def name(f):return f.relative_to(HERE).as_posix()


def content(f):
    if f==ROOT/'runs/far_heldofficial.log':
        # This assertion failure is a documented negative result in FAR.md.
        # Keep the message and line numbers, omit individual host prefixes.
        s=re.sub(r'File "[^"]+/verify\.py"','File "verify.py"',f.read_text())
        assert 'assert state[0] > 0 and slot == 0' in s and s.rstrip().endswith('AssertionError')
        return io.BytesIO(s.encode())
    return f.open('rb')


def links(f,s):
    # Remove equations and code blocks before resolving Markdown paths.
    s=re.sub(r'(?ms)^'+'```'+r'.*?^'+'```','',s)
    s=re.sub(r'\$\$.*?\$\$','',s,flags=re.S)
    s=re.sub(r'\$[^\n$]*\$','',s)
    for v in re.findall(r'\]\(([^)]+)\)',s):
        if v.startswith(('https://','http://','#','mailto:')):continue
        dest=unquote(v.split('#')[0])
        yield name(f),posixpath.normpath(posixpath.join(posixpath.dirname(name(f)),dest))


def gather():
    out={};refs=[];why=Counter();paths=[];total=0
    for f in sorted(set(allowed())):
        assert f.is_file() and not f.is_symlink(),name(f)
        if not f.stat().st_size:
            why['empty']+=1;continue
        if f.suffix not in BINARY:
            with content(f)as stream:s=stream.read().decode()
            held=(f.name.startswith(('r3raceRun','r3n8Go')) and s.rstrip().endswith('resource or time guard')
                  and 'Traceback' not in s and 'ModuleNotFoundError:' not in s)
            if f.suffix=='.log' and f.name!='far_heldofficial.log' and not held and any(t in s for t in BADLOG):
                why['aborted log']+=1;continue
            if f.suffix in ('.log','.json','.csv','.svg')and any(t in s for t in PRIVATE):
                why['private '+f.suffix]+=1;paths.append(name(f));continue
            if f.suffix=='.json':json.loads(s)
            if f.suffix=='.md':refs.extend(links(f,s))
            if f.suffix=='.py':compile(s,name(f),'exec')
        out[name(f)]=f;total+=f.stat().st_size
    missing=sorted(set((f,u)for f,u in refs if u not in out))
    print('files',len(out),'bytes',total,'links',len(refs),'excluded',dict(why))
    print('private',len(paths),paths[:20]);print('missing',len(missing),missing[:25])
    assert not missing
    for ref,h in ((ROOT/'models/r3focus.optiland.json',BEST),(ROOT/'models/r3limit.optiland.json',LIMIT),
                  (RESULT/'Optiland-submit-08.zip',SUBMIT)):
        assert name(ref)in out and digest(ref)==h
    info=json.loads((ROOT/'models/r3focus.report.json').read_text())
    other=json.loads((ROOT/'runs/independent_r3focus.json').read_text())
    assert info['official']and info['eligible'] and not info['violations']
    assert abs(info['score']-.0043005728929725135)<1.e-16 and abs(other['independent_score']-info['score'])<1.e-12
    newest=json.loads((ROOT/'models/r3limit.report.json').read_text())
    check=json.loads((ROOT/'runs/independent_r3limit.json').read_text())
    assert newest==json.loads((ROOT/'runs/r3limit_cli.json').read_text())
    assert newest['score']==.004300572892960446 and newest['status']=='eligible'and newest['official']
    assert abs(check['independent_score']-newest['score'])<1.e-12
    for ppm,status in [(1243,'counterexample'),(1244,'enclosed')]:
        metric=json.loads((RESULT/f'runs/r3limit_enclosure{ppm}.json').read_text())
        assert metric['sha256']==LIMIT and metric['result']==status
    assert digest(ROOT/'runs/r3compact.json')=='95fc56a4f49df84bf9386090c2893861f188e7220499829cb0ae238594860a39'
    compact=json.loads((ROOT/'runs/r3compactBlind.json').read_text())
    assert compact['kit']==digest(ROOT/'runs/r3compact_source.zip')
    assert compact['physical_hash']==digest(ROOT/'runs/r3compactBlind.npz')
    assert compact['all_16_identical'] and len(compact['verified_arrays'])==28
    blind,master='r3qblindBest','r3quarter_000_a3'
    for ext in ('.optiland.json','.report.json'):
        x,y=[(ROOT/'models'/(lab+ext)).read_bytes()for lab in (blind,master)]
        assert x.count(blind.encode())==1 and x.replace(blind.encode(),master.encode())==y
    def readrun(key):
        return json.loads((ROOT/'runs'/(key+'.json')).read_bytes())
    kit=readrun('r3eight_kit')
    src=ROOT/'runs/r3eight_source.zip'
    assert kit['kit']==digest(src)=='fab61afa3960bd91fbb1f56389ccca1028667a2b52f1c247edfa67f49dcd014d'
    with zipfile.ZipFile(src)as z:
        assert set(z.namelist())==set(kit['manifest'])|{'SHA256SUMS'}
        assert all(sha256(z.read(k)).hexdigest()==v for k,v in kit['manifest'].items())
    for method,label,count in [('0','r3eightReplay',22),('3','r3eightBest',15)]:
        tag='r3eightA'+method
        candidate=readrun(tag)
        assert candidate['physical_hash']==digest(ROOT/'runs'/(tag+'.npz'))
        assert candidate['kit']==kit['kit']and candidate['method']==method
        assert candidate['selection']==digest(ROOT/'runs/r3neighbor3_000.npz')
        assert len(candidate['verified_arrays'])==count
        desc=candidate['metadata']
        assert sum(desc['parts'])==desc['total']==6479784 and desc['trials']==98568
        lock=readrun(tag+'_audit')['locked']
        status=json.loads((ROOT/'models'/(label+'.report.json')).read_bytes())
        assert lock['eligible']and lock['key']==label and abs(lock['delta'])<1.e-12
        assert status['score']==lock['score'] and status['eligible']and status['official']
    for ext in ('.optiland.json','.report.json'):
        x,y=[(ROOT/'models'/(lab+ext)).read_bytes()for lab in ('r3eightReplay','r3neighbor3_000_locked')]
        assert x.count(b'r3eightReplay')==1 and x.replace(b'r3eightReplay',b'r3neighbor3_000_locked')==y
    return out


def final_checks(out):
    def verify(p,want):
        assert name(p)in out and digest(p)==want,name(p)
    def runfile(key):
        p=ROOT/'runs'/(key+'.json')
        assert name(p) in out
        return json.loads(p.read_bytes())
    ledger=runfile('r3eligible')
    assert ledger['best']['design']==LIMIT and ledger['best']['name']=='r3limit'
    assert ledger['eligible']==len(ledger['rows'])==ledger['summary']['matched']
    assert ledger['reports']==len(list((ROOT/'models').glob('*.report.json')))
    for entry in ledger['rows']:
        for suffix,field in (('.optiland.json','design'),('.report.json','report')):
            verify(ROOT/'models'/(entry['name']+suffix),entry[field])
    for batch,n in [('r3regrade',13),('r3airCLI',4)]:
        regraded=runfile(batch)
        assert regraded['cli']==runfile('r3regrade')['cli']
        assert len(regraded['records'])==regraded['evaluations']==n and regraded['max_delta']<1.e-12
        for item in regraded['records']:
            assert item['same_parsed_report'] and item['validation_rays']==49959
            verify(ROOT/'models'/(item['key']+'.optiland.json'),item['sha256'])
            verify(ROOT/'models'/(item['key']+'.report.json'),item['report'])
    for stem,identity in [('r3n8','999b54f4423b0e06f1672386ddfabbb911c3b434db8dffbed5a8fde66622d1c5'),
                          ('r3balance','3b86674ae1f427150172f958ccab2454b7ab7d70c0cfe82b3048dd7c7f60bcc2')]:
        plan=runfile(stem+'_plan');report=runfile(stem+'_report')
        verify(ROOT/'runs'/(stem+'_plan.json'),identity)
        assert report['plan']==identity
        for k,v in plan['sources'].items():verify(ROOT/k,v)
        for row in plan['rows']:
            slug=stem+'_'+row['key'];group=runfile(slug);review=stem+'_audit_'+row['key']
            audit=runfile(review)
            assert row==group['trial'] and group==audit['input'if stem=='r3n8'else'base']
            for k,v in group['files'].items():verify(ROOT/'runs'/k,v)
            if stem=='r3balance':verify(ROOT/'runs'/(review+'.json'),report['audit'][review])
    accepted={e['name']:e for e in ledger['rows']}
    def candidate(item,key):
        assert item['selected']==7164 and item['positions']==6479784 and item['projected']==98568
        assert item['checked']==24
        w=item['winner']
        assert w['key']==key and w['eligible'] and not w['violations']
        assert w['score']==accepted[key]['score'] and abs(w['delta'])<1.e-12
        assert runfile('independent_'+key)['independent_score']==w['independent']
        return w['score']
    for stem,identity in [('r3refract','48df63a05908326b0ce8ae49104e957c10db09d12adabee2dcff71c54d920b06'),
                          ('r3air','e54c1d09298cb12a12e222fcf4b5d93f4eeacda35a31b59034ea78301b443251')]:
        plan=runfile(stem+'_plan');report=runfile(stem+'_report')
        verify(ROOT/'runs'/(stem+'_plan.json'),identity)
        assert plan['input']==runfile('r3balance_report')['plan']
        assert report['plan']==identity and report['conditions']==len(plan['rows'])==24
        for k,v in plan['sources'].items():verify(ROOT/k,v)
        before=[];after=[]
        for row in plan['rows']:
            k=row['key'];tag=stem+'5_'+k
            audit=runfile(stem+'_audit_'+k);meta=runfile(tag)
            assert row==audit['row'] and meta['plan']==identity and meta['file']==audit['file']
            verify(ROOT/'runs'/(tag+'.npz'),meta['file'])
            verify(ROOT/'runs'/('r3balance5_'+k+'.npz'),meta['control'])
            assert meta['trials']==plan['roots'] and sum(meta['parts'])==plan['rays']
            assert meta['altered']==audit['changed'] and meta['returned']==audit['restored']
            assert audit['previous']==accepted['r3balance5_'+k+'_locked']['score']
            before.append(audit['previous']);after.append(candidate(audit['data'],tag+'_locked'))
        assert [sum(s<.00430065 for s in v)for v in (before,after)]==[report['before_hits'],report['after_hits']]
    seed_plan='498f04b1a560afa9a9a014b367244790ab6cbeb5f34e36129ef9acfc1f1e279f'
    for code in ('','a','b'):verify(ROOT/'runs'/('r3v64'+code+'_plan.json'),seed_plan)
    plan=runfile('r3v64_plan');report=runfile('r3v64_report')
    assert report['plan']==seed_plan and len(plan['rows'])==len(report['audits'])==64
    assert len({r['seed'] for r in plan['rows']})==64
    assert plan['threshold']==.00430065 and plan['margin']==1.e-9
    for k,v in plan['source'].items():verify(ROOT/k,v)
    completed={};short=[];changed=returned=0
    for row in plan['rows']:
        k=row['key'];review='r3v64_audit_'+k;group=runfile('r3v64_'+k);audit=runfile(review)
        verify(ROOT/'runs'/(review+'.json'),report['audits'][review])
        assert row==group['trial'] and audit['input']==group and audit['complete']!=group['short']
        for f,v in group['files'].items():verify(ROOT/'runs'/f,v)
        if group['short']:
            short.append(k)
            continue
        pair=[];budgets=[]
        for j,s in enumerate('ab'):
            tag='r3v64'+s+'5_'+k;meta=runfile(tag)
            assert meta['letter']==s and meta['plan']==seed_plan and meta['seed']==row['seed']
            assert meta['device']==report['device'] and meta['file']==group['files'][tag+'.npz']
            assert meta['trials']==plan['root_count'] and sum(meta['parts'])==plan['slots']
            budgets.append((meta['parts'],meta['pool']))
            pair.append(candidate(audit['items'][j],tag+'_locked'))
        assert budgets[0]==budgets[1]
        completed[k]=pair;changed+=audit['changed'];returned+=audit['returned']
    assert len(completed)==report['complete'] and short==report['short']
    assert report['nvalidated']==2*len(completed) and report['checked']==48*len(completed)
    assert changed==report['initial_altered'] and returned==report['initial_returned']
    target=plan['threshold']
    assert [sum(v[j]<target for v in completed.values())for j in (0,1)]==report['hits']
    assert [k for k,(a,b)in completed.items()if b<target<=a]==report['gained']
    assert [k for k,(a,b)in completed.items()if a<target<=b]==report['lost']
    telemetry=runfile('r3telemetry')
    verify(ROOT/'guard.py',telemetry['guard'])
    for grp in telemetry['groups'].values():
        for k,v in grp['attempts'].items():verify(ROOT/'runs'/(k+'.csv'),v['hash'])
    times=runfile('r3n8_time')
    assert times['plan']==runfile('r3n8_report')['plan'] and times['completed']==32
    for o in times['observations']:
        p=ROOT/'runs'/o['file']
        verify(p,o['hash']);verify(p.with_suffix('.csv'),o['telemetry'])
    compare=runfile('r3fit90_comparison')
    assert compare['groups']['alternatives']['pairs']==89 and compare['updates']==26
    assert runfile('r3matched90')['proposals']==1080
    joint=runfile('r3limit_join')
    assert joint['joint_upper']<2.29e-16 and joint['file']==LIMIT
    verify(ROOT/'runs/r3unbounded.json',joint['coverage'])
    verify(ROOT/'runs/r3enclosed0_64.json',joint['fixed_coverage'])
    assert runfile('r3unbounded')['complete']and runfile('r3enclosed0_64')['complete']
    for tag in ('r3phyR','r3phyE'):
        assert runfile(tag+'_rank')['total']==1125750
    kits=[p for p in out.values()if p.name.endswith('_source.zip')]
    assert len(kits)==7
    for p in kits:
        with zipfile.ZipFile(p)as z:
            assert z.testzip()is None and len(z.namelist())==len(set(z.namelist()))
            assert all(not key.startswith('/')and '..'not in PurePosixPath(key).parts for key in z.namelist())
    print('verified',ledger['eligible'],'matched designs,',len(kits),'standalone archives')


def check(path=DEST):
    with zipfile.ZipFile(path)as z:
        entries=z.namelist()
        assert len(set(entries))==len(entries)
        manifest=z.read('SHA256SUMS').decode().splitlines()
        assert len(manifest)+1==len(entries)
        files=set()
        for row in manifest:
            h,key=row.split('  ',1)
            assert key not in files and key!='SHA256SUMS'and not key.startswith('/')and '..'not in PurePosixPath(key).parts
            files.add(key)
            d=sha256()
            # Reading until EOF also checks the member CRC.
            with z.open(key)as f:
                while data:=f.read(CHUNK):d.update(data)
            assert d.hexdigest()==h,key
        assert sorted(files|{'SHA256SUMS'})==sorted(entries)
        assert z.read('Optiland-Doublet/models/r3focus.optiland.json')
        assert sha256(z.read('Optiland-Doublet/models/r3focus.optiland.json')).hexdigest()==BEST
        assert sha256(z.read('Optiland-Doublet/models/r3limit.optiland.json')).hexdigest()==LIMIT
        assert sha256(z.read('Optiland-Results/Optiland-submit-08.zip')).hexdigest()==SUBMIT
    h=digest(path)
    print('checked',len(files),'members',path.stat().st_size,'bytes',h)
    return h


def run(mode='inspect'):
    if mode=='verify':
        h=check()
        assert DEST.with_suffix('.zip.sha256').read_text()==h+'  '+DEST.name+'\n'
        return
    out=gather()
    if mode=='inspect':return
    final_checks(out)
    if mode=='audit':return
    assert mode=='release'and name(ROOT/'runs/r3cold_source.zip')in out
    assert name(ROOT/'runs/r3cold_audit.json')in out
    unsigned=ROOT/'Optiland-Doublet-R3.pending.tmp'
    with zipfile.ZipFile(unsigned,'w',zipfile.ZIP_DEFLATED,compresslevel=3)as bundle:
        rows=[]
        for key,p in out.items():
            # Stable filenames, timestamps, byte order, and separate SHA-256
            # for every item. No user names or host path in the index.
            info=zipfile.ZipInfo(key,date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info._compresslevel=3
            h=sha256();stat=p.stat()
            with content(p)as f,bundle.open(info,'w')as dest:
                while u:=f.read(CHUNK):h.update(u);dest.write(u)
            assert stat.st_mtime_ns==p.stat().st_mtime_ns and stat.st_size==p.stat().st_size,key
            rows.append(h.hexdigest()+'  '+key+'\n')
        bundle.writestr(zipfile.ZipInfo('SHA256SUMS',date_time=(1980,1,1,0,0,0)),''.join(rows))
    h=check(unsigned)
    unsigned.replace(DEST)
    DEST.with_suffix('.zip.sha256').write_text(h+'  '+DEST.name+'\n')


if __name__=='__main__':run(*sys.argv[1:])

