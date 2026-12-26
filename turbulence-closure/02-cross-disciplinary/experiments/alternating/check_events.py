"""Replay the two-period stress cases on CPU before validating the accelerator."""
from argparse import ArgumentParser
from pathlib import Path
from gatecheck import sample, methods, reference, Failed


def main(work):
    x=sample(work)
    print("case,member,k,fail,requests,reason")
    for i,p in enumerate(methods()):
        for j in (1,2,0,3):
            try:
                _,c=reference(p,x[j],p.k*2)
                print(i,j,p.k,0,c,"survived",sep=",",flush=True)
            except Failed as ex:
                print(i,j,p.k,ex.step,"",ex,sep=",",flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    main(parser.parse_args().work)
