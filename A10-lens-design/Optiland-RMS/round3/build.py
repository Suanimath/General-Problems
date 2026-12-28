import subprocess
subprocess.run(['g++','-march=native','-O3','-fPIC','-shared','-fno-math-errno','trace.cpp','-o','trace.so'],check=True)
