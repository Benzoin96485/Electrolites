"""CASPT2-K transitions against a projected determinant solve and spin-orbital bit strings.

Use python -m benchmarks.caspt2k_transitions [--case beh2] [--fit] [--gpu] [--probe].
"""
import argparse
from types import SimpleNamespace

import numpy as np
from pyscf import fci
from pyscf.fci import cistring

from benchmarks import fic_mrci_transitions as ci
from benchmarks.caspt2k_orbitals import determinants
from benchmarks.caspt2k_response import solve
from benchmarks.fic_nevpt_transitions import references
from electrolites import somf
from electrolites.caspt2k_transitions import state_interaction

# Mixed state-averaged CASCI, solver options. Other references use different
# orbital subspaces, with a reflection and controlled active-external rotation.
MODELS = {
    'lih': [(False, dict(active_basis='reference')),
            (False, dict(active_basis='canonical', coupled=False, shift=.18))],
    'beh2': [(False, dict(active_basis='canonical', shift=.2, imag_shift=.15)),
             (True, dict(active_basis='reference', coupled=False, imag_shift=.14))],
    'water': [(False, dict(active_basis='reference', shift=.1, treg=.03)),
              (True, dict(active_basis='canonical', shift=.18, imag_shift=.12))],
}


def _state(control, options):
    mc = control.mc
    e, rank, ref, psi = determinants(mc, options, control.g, state=True)
    return _explicit(mc, options['nfrozen'], e, rank, ref, psi)


def _explicit(mc, f, e, rank, ref, psi):
    """Restore frozen occupations and transform determinants to a common frame."""
    weight = np.vdot(ref.c0, psi)**2
    hp = ref.full_space().apply_2e(ref.h1, ref.eri, psi)
    rayleigh = np.vdot(psi, hp)+ref.efrozen+ref.enuc
    n = mc.mo_coeff.shape[1]
    ne = tuple(k+f for k in ref.nelec)
    alpha, beta = [cistring.make_strings(range(n), k) for k in ne]
    if f:
        # Embed by matching all-electron occupation bit strings.
        core = (1 << f)-1
        rows = (alpha & core) == core
        cols = (beta & core) == core
        full = np.zeros((len(rows), len(cols)))
        full[np.ix_(rows, cols)] = psi
        psi = full
    change = mc.mo_coeff.T @ mc._scf.get_ovlp() @ mc._scf.mo_coeff
    psi = fci.addons.transform_ci_for_orbital_rotation(psi, n, ne, change)
    state = {(int(a) << n) | int(b): psi[i, j]
             for i, a in enumerate(alpha) for j, b in enumerate(beta)}
    return SimpleNamespace(energy=e, rank=rank, weight=weight, rayleigh=rayleigh, state=state)


def check(name, fitted, model, backend='cpu', probe=False):
    mixed, options = model
    inputs = references(name, fitted, mixed)
    roots, refs, errors = [], [], []
    for control, mc, root, _ in inputs:
        frozen = control.options['nfrozen']
        pt = solve(mc, backend, root=root, nfrozen=frozen, **options)
        if mixed:
            control.mc.e_tot = mc.e_states[root]
        ref = _state(control, dict(options, root=control.options['root'], nfrozen=frozen))
        if ref.rank != sum(s.rank*s.next for s in pt._subs):
            raise ArithmeticError('inconsistent rank in the determinant comparison')
        roots.append(pt)
        refs.append(ref)
        errors.append([abs(pt.e_tot-ref.energy), abs(1./(1.+pt.norm)-ref.weight)])
    mf = inputs[0][0].mc._scf
    c = mf.mo_coeff
    pairs = []
    for i in range(3):
        for j in range(3):
            tr = roots[i].transition(roots[j])
            ov, g = ci.blocks(refs[i].state, refs[j].state, len(c))
            pairs.append([abs(ov-tr.overlap), np.max(abs(c @ g @ c.T-tr.spin_blocks(True)))])
    if probe:
        a = np.random.default_rng(235).normal(size=(3, len(c), len(c)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    so, soc = ci.soc_test(mf, refs[0].state, refs[2].state, [roots[0], roots[2]], z,
                          solve=state_interaction)
    return roots, refs, so, z, np.r_[np.max(errors, axis=0), np.max(pairs, axis=0), soc]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=MODELS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or MODELS:
        for model in MODELS[case]:
            roots, refs, _, _, errors = check(case, args.fit, model,
                                              'gpu' if args.gpu else 'cpu', args.probe)
            sep = max(abs(r.e_tot-a.rayleigh) for r, a in zip(roots, refs))
            print(case, model, 'singlet overlap', roots[0].transition(roots[1]).overlap,
                  'energy vs Rayleigh', sep, 'errors', errors.tolist(), flush=True)
            if np.max(errors) > 1.e-8:
                raise ArithmeticError('inconsistent CASPT2-K transitions')
