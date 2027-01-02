"""Spin tensor contractions against full determinant solves and bit strings."""

import argparse

import numpy as np
from pyscf.fci import cistring

from benchmarks import caspt2k_transitions as kt
from benchmarks import fic_mrci_transitions as ci
from benchmarks import mrpt2_transitions as pt
from benchmarks.fic_nevpt_transitions import references
from electrolites import mrpt2_spin as spin
from electrolites import somf

OPTIONS = {'caspt2': dict(shift=.18, imag_shift=.12),
           'caspt2-k': dict(active_basis='canonical', shift=.2, treg=.03),
           'fic': {}, 'sc': {}}
ORDERS = ('reference', 'first', 'expanded', 'full')


def _zero(mc):
    """Pad the frozen, correlated core and virtual bits in the input frame."""
    n, core = mc.mo_coeff.shape[1], (1 << mc.ncore)-1
    alpha, beta = [[(int(x) << mc.ncore) | core for x in cistring.make_strings(range(mc.ncas), k)]
                   for k in mc.nelecas]
    return {(a << n) | b: mc.ci[i, j] for i, a in enumerate(alpha) for j, b in enumerate(beta)}


def _targets(left, right, n):
    """Separate constant, odd and quadratic parts using signed couplings."""
    def data(ref):
        norm = 1./ref.weight-1.
        plus = {k: x/np.sqrt(ref.weight) for k, x in ref.state.items()}
        minus = {k: 2*ref.zero.get(k, 0.)-x for k, x in plus.items()}
        return [ref.zero, plus, minus, ref.state], norm

    a, ni = data(left)
    b, nj = data(right)
    out = [ci.blocks(x, y, n) for x, y in zip(a, b, strict=True)]
    zero, plus, minus, full = [np.r_[s, g.ravel()] for s, g in out]
    return dict(zip(ORDERS, (zero, zero+.5*(plus-minus), plus-.5*(ni+nj)*zero, full)))


def states(name, fitted, model, backend, options):
    roots, refs = [], []
    for control, mc, i, _ in references(name, fitted, True):
        control.mc.e_tot = mc.e_states[i]
        if model == 'caspt2-k':
            f = control.options['nfrozen']
            solved = kt.solve(mc, backend, root=i, nfrozen=f, **options)
            ref = kt._state(control, dict(options, root=0, nfrozen=f))
        else:
            solved = pt.solve(control, model, options, backend, mc=mc, root=i)
            ref = pt._state(control, model, options)
        ref.zero = _zero(control.mc)
        roots.append(solved)
        refs.append(ref)
    return roots, refs


def check(name, fitted, model, backend='cpu', *, probe=False, options=None):
    roots, refs = states(name, fitted, model, backend, OPTIONS[model] if options is None else options)
    kind = 'sc' if model == 'sc' else 'fic'
    mf = roots[0].mc._scf
    c, n = mf.mo_coeff, mf.mol.nao
    errors = []
    for i, j in ((0, 1), (0, 2), (2, 0), (2, 2)):
        for order, ref in _targets(refs[i], refs[j], n).items():
            tr = spin.transition(roots[i], roots[j], kind=kind, order=order)
            g = ref[1:].reshape(2, 2, n, n)
            errors.append((abs(tr.overlap-ref[0]), np.max(abs(tr.spin_blocks(True)-c@g@c.T))))
    if probe:
        z = np.random.default_rng(229).normal(size=(3, n, n))
        z = (z-z.swapaxes(1, 2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    middle = ci._lower(refs[2].state, n)
    components = [refs[0].state, refs[1].state, refs[2].state, middle, ci._lower(middle, n)]
    h = ci.operators(mf, components, z)[0]
    actual = np.block([[spin.somf_block(a, b, z, kind=kind) for b in roots] for a in roots])
    return roots, refs, z, h, np.r_[np.max(errors, axis=0), np.max(abs(h-actual))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=ci.CASES, action='append')
    parser.add_argument('--model', choices=OPTIONS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    for name in args.case or ci.CASES:
        for model in args.model or OPTIONS:
            roots, _, _, h, errors = check(name, args.fit, model, 'gpu' if args.gpu else 'cpu',
                                           probe=args.probe)
            print(name, model, 'errors', *errors, 'max_soc', np.max(abs(h)))
