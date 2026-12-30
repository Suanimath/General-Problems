"""Specialize the front screen to paired physical jumps. Hold fixed
the four d-line parameters and use a new gauge for the two air surfaces.
"""
from d5_frontgrid import *
import d5_frontgrid as fg,d5_frontpass as fp
def paired():
    src=fg.skeleton()+'\n'+Path('d5_frontscreen.h').read_text()
    vals='I '+','.join(n+'[3]' for n in 'H2 U2 V2 C2 J2 dh2 du2 dh3 du3 B3 b3 b4 a4_ u4_ v4_ dd db'.split())+';'
    src=src.replace('I image0[3],power0[3];',vals+'\n    I image0[3],power0[3];')
    src=src.replace('        return A.valid()&&D.valid();',Path('d5_contactmake.h').read_text()+'\n        return A.valid()&&D.valid();')
    head=src[:src.index('// Exact Snell propagation')]
    tail=src[src.index('struct Pupil5{'):]
    return head+'\n'+Path('d5_contact.h').read_text()+'\n'+tail.replace('off5(','off_contact5(').replace('L.axis(','axis_contact5(L,')
def use():
    fg.code=paired
    fp.code=paired
def verify(*args):
    use();fg.check(*args)
def walk(*args):
    use();fp.run(*args)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
