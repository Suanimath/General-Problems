"""Search a homogeneous spin/radial dictionary using integer coefficient vectors."""
from collections import defaultdict
from itertools import combinations_with_replacement
from math import comb, gcd

def primitive(v):
    g = gcd(*v)
    if not g:
        return tuple(v)
    if next(x for x in v if x) < 0:
        g = -g
    return tuple(x//g for x in v)


def target(d):
    vals = defaultdict(int)
    for i in range(d+1):
        q = comb(d, i)
        for a, b, sign in ((1,0,1), (0,1,-1), (2,1,-1), (1,2,1)):
            vals[a+i,b+d-i] += sign*q
    return tuple(vals[i,j] for i in range(1,d+3) for j in range(i))


def vector(d,h,a,g,b,m):
    # p=1, r=B, conjugate(r)=C. Output spin -ell. Imaginary part
    # (minus its swapped polynomial) costs no complex arithmetic here.
    ell = h + g
    vals = defaultdict(int)
    for spin, radial in ((h,a), (g,b)):
        u, v = max(spin,0)+radial, max(-spin,0)+radial
        for i in range(m+1):
            for j in range(m+ell+1):
                vals[u+i,v+j] += comb(m,i)*comb(m+ell,j)
    assert max(max(pair) for pair in vals) <= d+2
    return tuple(vals[i,j]-vals[j,i] for i in range(1,d+3) for j in range(i))


def dictionary(d):
    features = [(h,a) for h in range(d+3) for a in range(d+3-h)]
    for (h,a),(g,b) in combinations_with_replacement(features, 2):
        for i in ([h,-h] if h else [0]):
            for j in ([g,-g] if g else [0]):
                l = i+j
                m = d+2-a-b-max(h,g,l)
                if l < 0 or m < 0:
                    continue
                vals = vector(d,i,a,j,b,m)
                if any(vals):
                    yield (i,a,j,b,m), vals


def support(term):
    i,a,j,b,m = term
    return {("I",abs(i),a),("I",abs(j),b),("O",i+j,m)}


def price(entries):
    return sum(1+(x[1]!=0) for x in entries)


def eliminate(v, base):
    for n, row in base:
        if v[n]:
            a,b = v[n], row[n]
            v = primitive([b*x-a*y for x,y in zip(v,row)])
    return v


def span(vectors):
    rows = []
    for v in vectors:
        u = eliminate(v,rows)
        if any(u):
            rows.append((next(i for i,t in enumerate(u) if t), u))
    return rows


class Search:
    def __init__(self, degrees):
        self.symbols = {}
        self.twos = 0
        self.groups = []
        for d in degrees:
            pairs = {}
            for term, vals in dictionary(d):
                mask = 0
                for x in sorted(support(term)):
                    bit = self.symbols.setdefault(x, 1<<len(self.symbols))
                    mask |= bit
                    if x[1]:
                        self.twos |= bit
                pairs[(mask, primitive(vals))] = term
            self.groups.append((d, list(pairs), target(d)))
        self.visited = set()
        self.solutions = []

    def extra(self, mask):
        return mask.bit_count()+(mask & self.twos).bit_count()

    def unpack(self, mask):
        return sorted(k for k,v in self.symbols.items() if mask&v)

    def search(self, budget, all_solutions=False):
        self.visited.clear()
        self.solutions.clear()
        self._visit(0,budget,all_solutions)
        return [self.unpack(x) for x in self.solutions]

    def _visit(self, mask, budget, full):
        if mask in self.visited:
            return
        self.visited.add(mask)
        for d, pairs, t in self.groups:
            pivots = span(row for bits,row in pairs if bits & mask == bits)
            residual = eliminate(t,pivots)
            if not any(residual):
                continue
            # A single coordinate of the reduced target is nonzero. Every
            # solution adds at least one column with this property too.
            options = set()
            j = next(i for i,v in enumerate(residual) if v)
            for bits,row in pairs:
                add = bits & ~mask
                if add and add not in options and self.extra(add) <= budget and eliminate(row,pivots)[j]:
                    options.add(add)
            minimal = []
            for x in sorted(options,key=lambda v:(self.extra(v),v)):
                if not any(a & x == a for a in minimal):
                    minimal.append(x)
            for x in minimal:
                self._visit(mask|x,budget-self.extra(x),full)
                if self.solutions and not full:
                    return
            return
        self.solutions.append(mask)


if __name__ == "__main__":
    for d in range(4):
        solver = Search(range(d,-1,-1))
        print(d, len(solver.symbols), [len(g[1]) for g in solver.groups],flush=True)
        for threshold in range(max(3,3*d),3*d+5):
            solutions=solver.search(threshold)
            print(threshold, len(solver.visited), solutions[:1],flush=True)
            if solutions:
                break
