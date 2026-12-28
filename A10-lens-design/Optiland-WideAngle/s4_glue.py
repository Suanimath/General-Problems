"""Write a 15-surface prescription for subsequent external release CLI validation."""
from x4glue import prep,build
import sys
if __name__=='__main__':
    src,dst=sys.argv[1:3]
    prep(src,dst)
    build(dst)

