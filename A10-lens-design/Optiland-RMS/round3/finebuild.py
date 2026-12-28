from pathlib import Path
import subprocess
s=Path('signed.cpp').read_text()
for a,b in [('4.07985','4.07998'),('79.999-','79.9997-'),('10.0006','10.00015'),('2.0005','2.00015'),('1.0016+.001','1.00122+.0003'),('?.0003:1.001)','?.0002:1.00045)')]:s=s.replace(a,b)
Path('fine.cpp').write_text(s)
subprocess.run(['g++','-march=native','-O3','-fPIC','-shared','-fno-math-errno','fine.cpp','-o','libfine.so'],check=True)
