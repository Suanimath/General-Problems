"""Preflight both W6 resolutions and local geometry refinement in a single lease."""
from types import SimpleNamespace
from w6gpu import pilot
from w6opt import experiment
pilot(SimpleNamespace(source=['s4ash','KWp3','KTp2','vH7','vI1','zH70','zN0','zP1','zQ1'],
                      out='runs/w6gp_cal.json'))
experiment(SimpleNamespace(source=['KWp3','KTp2','vH7','zP1'],steps=12,out='runs/w6gp_init.json'))
