"""Same opponent, same grid, same repeat. Cost to 10% is a separate question."""
from bridge import previous, reuse
from contract import BASES, SOLVERS, METHODS, PRIMARY

second = previous("assess")
stats1, changed = second.stats1, second.changed
REFS = tuple(dict.fromkeys((*BASES, "fourier", "etd2", "diagonal", "etd2_wide", "rk4")))
PAIRS = [(m, r) for m in METHODS for r in SOLVERS if m != r and (m == PRIMARY or r in (*REFS, PRIMARY))]


# Strict charges use the opponent's core allowance (10*S for both Exponax paths).
# The second column charges the same output snapshots to the prepared Fourier solver.
assess = reuse(second.assess, PAIRS=PAIRS)
summary = reuse(second.summary, KEY_REFS=REFS)
