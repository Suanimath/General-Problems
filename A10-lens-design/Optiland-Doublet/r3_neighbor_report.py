"""Supply itertools for the frozen report routine without editing it.

The frozen file omits this standard library import only used by its final
pairwise summary. The solver, budget, ranking, stored trials and validations
are consumed unchanged. Recheck plan fingerprints before reading any scores.
"""
import itertools,sys
import r3_neighbor_eval as evaluation

def run(label='r3n8'):
    nb=evaluation.nb
    plan=nb.readfile('runs/'+label+'_plan.json')
    assert plan['sources']==nb.fingerprint()
    evaluation.itertools=itertools
    evaluation.report(label)


if __name__=='__main__':run(*sys.argv[1:])

