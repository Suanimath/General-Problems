"""Continuation to positive engineering margins within the nominal rules.
Only the search parameters are changed. The independent audit is unchanged.
"""
from w6pixel import main
CONTROL={
   'ef=23.52001,fn=3.800002':'ef=23.5200003,fn=3.8000001',
   '.999954':'.999990',
   '12.00006':'12.000005',
   ':2.00006)':':2.000005)',
   ':1.00006)':':1.000005)',
   '79.99988':'79.99999',
   '.019998':'.0199999'
}
def adapt(source):
    for old,new in CONTROL.items():
        if old not in source:raise ValueError(old)
        source=source.replace(old,new)
    return source
if __name__=='__main__':main(adapt,CONTROL)
