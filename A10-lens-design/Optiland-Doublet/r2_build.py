"""Build the portable scalar parity test with the same formulas as the CUDA code."""
import subprocess
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off',
                '-shared','r2_cpu.cpp','-o','r2cpu.so'],check=True)
subprocess.run(['g++','-std=c++17','-O3','-fPIC','-fno-fast-math','-ffp-contract=off',
                '-march=native','-shared','r2_lm.cpp','-o','r2lm.so'],check=True)
