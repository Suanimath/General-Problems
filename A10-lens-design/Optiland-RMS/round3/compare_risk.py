"""Check raw adjoint variances against paired physical symmetric perturbations."""
from pathlib import Path
import sys,csv,json
import numpy as np
def verify(key):
 risk=json.loads(Path('runs/risk_'+key+'.json').read_text())
 for tag,field in [(risk['source'],'source_variance_diagonal_um2'),(key,'variance_diagonal_um2')]:
  q=np.array(risk[field])
  q=np.delete(q,[8,19])
  rows=list(csv.DictReader(Path('runs/sensitivity_'+tag+'.csv').open()))
  assert len(rows)==len(q)*2 and all(a["geometric_test"]=="ok" for a in rows)
  m=np.array([float(a['rms_um']) for a in rows]).reshape(-1,2)
  delta=np.array([float(a['change_nm']) for a in rows]).reshape(-1,2)
  base=np.mean(m-delta/1000.)
  num=np.mean(m**2,axis=1)-base**2
  rel=np.linalg.norm(num-q)/np.linalg.norm(num)
  print(tag,'RMS',base,'spacing plus radius variance',num[:-1].sum(),'max increment nm',delta[:-1].max(),'relative discrepancy',rel)
  # 1 um / 10 ppm perturbation vs first-order, including nominal-curvature term.
  assert rel<.02
if __name__=='__main__':verify(sys.argv[1])
