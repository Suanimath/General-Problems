"""Cross-check the two paraxial inverses and the independent score crosswalk."""
from r5rest_chart import validate
from r5rest_track import validate as track
from r5rest_link import compare
if __name__=='__main__':
    validate()
    track()
    compare()
    from r5rest_siew import run
    run()
