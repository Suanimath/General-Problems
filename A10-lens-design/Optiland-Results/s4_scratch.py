"""Tiny guarded runs on isolated tmpfs. No writes into the input tree.

Copy code and explicit inputs. Avoid linked data to ensure a script that
writes an output name never modifies its namesake in the original checkout.
Last argv words are the ordinary guard.py arguments. The scratch root
belongs to this run alone, created by mktemp -d /dev/shm/opti-round4.XXXXXXXX
"""
from pathlib import Path
import os,shutil,sys,stat,fcntl
root=Path(__file__).resolve().parent.parent
dirs=dict(r='Optiland-RMS/round3',w='Optiland-WideAngle',d='Optiland-Doublet',s='Optiland-Results')
def copy(src,dst,data=False):
    if (not src.is_file() or src.is_symlink() or src.stat().st_size>5*2**20
            or src.resolve().is_relative_to(root) is False):raise RuntimeError(str(src))
    if data and dst.exists():
        if dst.read_bytes()!=src.read_bytes():raise FileExistsError(dst)
        return
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dst)
def start():
    work=Path(sys.argv[1]).resolve(strict=True)
    kind=sys.argv[2];here=work/dirs[kind];source=root/dirs[kind]
    if work.parent!=Path('/dev/shm') or not work.name.startswith('opti-round4.'):raise RuntimeError('bad path')
    if work.stat().st_uid!=os.getuid() or stat.S_IMODE(work.stat().st_mode)!=0o700:raise RuntimeError('require isolated directory')
    lock=open(work/'active.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if shutil.disk_usage(work).free<1400*2**20:raise RuntimeError('insufficient tmpfs')
    for folder in ('models','runs','tmp','tmp/cache','tmp/home'):
        (here/folder).mkdir(exist_ok=True,parents=True)
    for p in source.iterdir():
        if p.suffix in {'.py','.so','.cpp','.h','.hpp','.c','.cu','.cuh','.json'} and p.is_file():
            copy(p,here/p.name)

    if sys.argv[3]!='-':
        for name in sys.argv[3].split(','):
            p=Path(name)
            if p.is_absolute() or '..' in p.parts:raise ValueError('relative inputs')
            copy(source/p,here/p,True)
    os.chdir(here)
    if sum(t.stat().st_size for t in work.rglob('*') if t.is_file())>56*2**20:
        raise RuntimeError('56 MiB limit, archive the completed trajectories first')
    os.environ.update(TMPDIR=str(here/'tmp'),HOME=str(here/'tmp/home'),CUPY_CACHE_DIR=str(here/'tmp/cache'),
       CUDA_CACHE_PATH=str(here/'tmp/cache'),XDG_CACHE_HOME=str(here/'tmp/cache'),PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0,str(root/dirs['d']))
    from guard import supervise
    sys.argv=sys.argv[:1]+sys.argv[4:]
    if not sys.argv[1].isalnum()or Path(sys.argv[2]).name!=sys.argv[2]:raise ValueError('unsafe arguments')
    with Path('runs/'+sys.argv[1]+'.log').open('x') as handle:
        sys.stdout.flush();sys.stderr.flush()
        os.dup2(handle.fileno(),1);os.dup2(handle.fileno(),2)
        supervise(root)
if __name__=='__main__':start()

