"""Compile the independent physical trace library."""
import subprocess
subprocess.check_call(['g++','-O3','-std=c++17','-fPIC','-shared','-march=native','-fno-math-errno','rays.cpp','-o','librays.so'])
subprocess.check_call(['g++','-O3','-std=c++17','-fPIC','-shared','-march=native','-fno-math-errno','wave.cpp','-o','libwave.so'])
