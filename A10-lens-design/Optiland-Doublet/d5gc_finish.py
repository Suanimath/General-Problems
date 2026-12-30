"""Resume the BPH doublet experiment. Completed fits are recovered from
individually verified checkpoints. Tests run once unless explicitly rerun.
The outer worker must be the existing low-priority thermal guard.
"""
import os,sys,traceback
from pathlib import Path
def run():
    assert os.getenv('DEVICE_RMS')!='gpu'
    import d5gc_certificate as cert
    import d5gc_report as report
    import d5gc_cplscan as scan
    import d5gc_focus as focus
    import d5gc_profile as profile
    import d5gc_energy as energy
    import d5gc_contact as contact
    failed=[]
    for name,action in [('certificate',cert.proof),('certRays',cert.rays),('focus',focus.test),
                        ('profile',profile.verify),('energy',energy.verify),('bond',contact.run)]:
        if Path('runs/d5gc_'+name+'.json').exists():continue
        try:action()
        except Exception:
            failed.append(name)
            traceback.print_exc()
    scan.run()
    report.report()
    if failed:raise RuntimeError(failed)
if __name__=='__main__':run()
