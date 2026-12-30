"""Optimize the nominal clear apertures together with the lens, with strictly
positive radial margins. Compare to W6 margin2 with the same focal, track,
thickness and distortion targets. The physical stop radius is never trimmed.
"""
import sys
import w6pixel
from w6margin2 import CONTROL
PROFILES={
    'wide':('1.000010','.000120'),
    'trim':('1.000002','.000030'),
    'fine':('1.000001','.000012')}
def controls(profile):
    scale,floor=PROFILES[profile]
    d=dict(CONTROL)
    d.update({'fmax(5e-5,1.-sq(c*r))':'fmax(1e-10,1.-sq(c*r))',
      'sqrt(env.h[i])*1.000010+.000120':'sqrt(env.h[i])*'+scale+'+'+floor})
    return d
def adapt(src,target):
    for a,b in target.items():
        if a not in src:raise ValueError(a)
        src=src.replace(a,b)
    return src
if __name__=='__main__':
    name=sys.argv.pop(1)
    target=controls(name)
    w6pixel.main(lambda s:adapt(s,target),target)
