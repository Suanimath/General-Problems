"""One grey lens. Optional second material with a different transmission curve."""
from x4mount import *
import sys
def prepare(src,dst,position,material):
    z,I=load(src)
    I=I.copy();k=int(position)-1
    old=I[k];idx=names.index(material)
    assert idx in known and dst.startswith('x4') and not Path('models/'+dst+'.json').exists()
    proposed=I.copy();proposed[k]=idx
    z=transfer(z,G[I],G[proposed])
    p=json.load(open('models/'+src+'.json'))
    save(dst,z,proposed,p['slot'],p['efl'],p['fno'])
    print(dst,old,idx,coords[idx]-coords[old],alpha[idx]-alpha[old],flush=True)
def main(args):
    for spec in args:
        try:
            fields=spec.split(',')
            if fields[0]=='exchange':prepare(*fields[1:])
            else:mount(*fields)
        except (ValueError,ArithmeticError,FileNotFoundError)as exc:print('error',spec,str(exc)[:70],flush=True)
if __name__=='__main__':main(sys.argv[1:])

