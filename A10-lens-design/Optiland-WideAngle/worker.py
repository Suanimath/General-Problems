"""Ensure that a killed supervisor cannot leave an optical worker behind."""
import ctypes
import os
import signal
import sys

parent=int(sys.argv[1])
# Linux PR_SET_PDEATHSIG is inherited across the subsequent ordinary exec.
libc=ctypes.CDLL(None,use_errno=True)
if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:
 raise OSError(ctypes.get_errno(),'cannot set parent-death signal')
if os.getppid()!=parent:
 raise SystemExit('supervisor exited before the worker started')
os.execv(sys.executable,[sys.executable,'-u',*sys.argv[2:]])
