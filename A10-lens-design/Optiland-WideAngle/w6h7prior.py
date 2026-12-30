from pathlib import Path
from H7.prior import main
from H7.series import handoff
import argparse
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--prior-only',action='store_true')
    args=parser.parse_args()
    main(args.output)
    if not args.prior_only:
        handoff(args.output)
