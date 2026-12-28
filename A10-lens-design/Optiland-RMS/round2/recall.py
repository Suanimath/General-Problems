"""Rerank earlier distinct glass combinations under the signed constraints."""
from lattice import *
def run(tag):
 files=['dense11','tq11_68','a1f.npz','a2f.npz','a3f.npz','at11f.npz','tfixed.npz','tpriced.npz','spbet.npz','co11.npz','co3.npz','co12.npz','bet11.npz','lat11.npz','lat3.npz','full.npz']
 Z,I=shortlist(files,6600 if MODE==11 else 1200)
 print('stop',MODE,'count',len(Z))
 if MODE==3:
  # For the separate stop, choose an initial fraction of the available air space.
  Z[:,23]=5.
 solve_designs(Z,I,tag,subset=768)
if __name__=='__main__':run(sys.argv[1])
