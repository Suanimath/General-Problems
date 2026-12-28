"""One queue admission for small stop-family screens and frozen-field audits."""
import sys
from branch_multimod import run
from branch_fields import evaluate
if __name__=='__main__':
 for spec in sys.argv[1:]:
  if ',' in spec:run(spec)
  else:evaluate(spec,256,.125)
