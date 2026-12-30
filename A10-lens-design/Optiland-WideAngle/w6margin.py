"""Continuation to positive engineering margins within the nominal rules.
Only the search parameters are changed. The independent audit is unchanged.
"""
from w6pixel import main
CONTROL={
   'ef=23.52001,fn=3.800002':'ef=23.520002,fn=3.8000005',
   '.999954':'.999970',
   '12.00006':'12.00002',
   ':2.00006)':':2.00002)',
   ':1.00006)':':1.00002)',
   '79.99988':'79.99996',
   '.019998':'.0199995'
}
def adapt(source):
    for old,new in CONTROL.items():
        if old not in source:raise ValueError(old)
        source=source.replace(old,new)
    return source
if __name__=='__main__':main(adapt,CONTROL)
