"""Stop an auxiliary CPU check before our pending GPU lock starts its worker."""
import os,signal,sys,runpy
from pathlib import Path
marker=Path("runs/"+sys.argv[1]+".csv")
def ensure_queued(*args):
    if marker.exists():raise SystemExit("GPU turn")
signal.signal(signal.SIGALRM,ensure_queued)
signal.setitimer(signal.ITIMER_REAL,.08,.08)
try:
    ensure_queued()
    sys.argv=sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    signal.setitimer(signal.ITIMER_REAL,0,0)
