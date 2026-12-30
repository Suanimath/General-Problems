"""Run a competition adapter under the same one-core supervisor as the companion."""
from pathlib import Path
import os,sys,runpy
root=Path(__file__).resolve().parents[3]/'Optiland-RMS/round3'
assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['SLOT']='11'
assert sys.argv[1].startswith('r5rest_') and Path(sys.argv[1]).name==sys.argv[1]
os.chdir(root)
sys.path.insert(0,str(root))
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
