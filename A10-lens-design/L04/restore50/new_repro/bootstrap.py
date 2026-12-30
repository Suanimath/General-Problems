"""Create an isolated package tree with no write to system Python."""
from pathlib import Path
import os, subprocess as sp, sys
base=Path(__file__).resolve().parent
work=base/'.work'
work.mkdir(exist_ok=True)
os.environ['TMPDIR']=str(work)
os.environ['PIP_DISABLE_PIP_VERSION_CHECK']='1'
os.environ['PIP_NO_CACHE_DIR']='1'
os.environ['PIP_NO_INPUT']='1'
if Path(work/'lib').exists():
    raise FileExistsError('use a new working directory')
sp.run([sys.executable,'-m','pip','install','--no-compile','--only-binary=:all:','--target',str(work/'lib'),'-r',str(base.parent/'requirements.lock')],check=True)
