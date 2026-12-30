"""Short chart and independent derivative checks; execute via the CPU guard."""
import os,sys
from w5rest_factor import validate as factor
from w5rest_profile import validate as profile
from w5rest_chord import diagnostic as chord
if __name__=='__main__':
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    what=sys.argv[1:] or ('factor','profile','chord')
    if 'factor' in what:factor()
    if 'profile' in what:profile()
    if 'chord' in what:chord('s4ash','64')
