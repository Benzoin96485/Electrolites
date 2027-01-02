"""Dipolar spin-spin operators versus explicit ordered-pair Pauli matrices."""

import argparse
from itertools import product

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.data import nist

from electrolites import fic_mrci_transitions as ci
from electrolites import fic_nevpt_transitions as pt
from electrolites import fic_spin_spin as spin
from electrolites import somf, spin_spin
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_nevpt import fic_nevpt

_H5 = 'H 0 0 0; H .05 .1 .76; H .1 .3 2.2; H 0 0 3.0; H .6 .1 4.5'
CASES = {
    'h6': (_H5+'; H 0 .2 4.95', 4, 0),
    'h5': (_H5, 3, 0),
    'lih3': ('Li 0 0 0; H .1 .2 1.6; H 1.2 0 -.9; H -.1 1.6 -.8', 4, 1),
}
MODELS = ('mrci', 'ddci3', 'nevpt4')


def references(name, fitted):
    atom, n, nf = CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', spin=n % 2, verbose=0)
    mf = scf.ROHF(mol) if mol.spin else scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13, max_cycle=180)
    if not mf.converged:
        raise ArithmeticError('unconverged mean field')
    refs = []
    for na in range((n+1)//2, n+1):
        mc = mcscf.CASCI(mf, n, (na, n-na))
        mc.canonicalization = False
        if 2*na == n:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.fcisolver.spin = 2*na-n
        mc.fcisolver.conv_tol = 1.e-14
        mc.kernel(mf.mo_coeff)
        if not np.all(mc.converged):
            raise ArithmeticError('unconverged CASCI')
        refs.append(mc)
    return refs, nf


def solve(refs, nf, mode, backend):
    out = []
    for mc in refs:
        fit = getattr(mc, 'with_df', None)
        kw = dict(backend=backend, nfrozen=nf, density_fit=fit)
        if mode.startswith('nevpt'):
            r = fic_nevpt(mc, order=int(mode[5:]), renormalize=True, **kw)
        else:
            r = fic_mrci(mc, method=mode, conv_tol=1.e-9, max_cycle=180, **kw)
        out.append(r)
    return out


def pauli(states, v):
    """Explicit <a_ra a_pb psi_i | a_sc a_qd psi_j> for every M component."""
    n = states[0].norb
    components = [x for st in states for x in st.components]
    m = len(components)
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    w = np.einsum('xypqrs,xac,ybd->abprcdqs', v, sigma, sigma).reshape(4*n*n, -1)/8
    remove = (fci.addons.des_a, fci.addons.des_b)
    channels = {}
    for j, (_, x, ne) in enumerate(components):
        for a, b in product(range(2), repeat=2):
            rest = ne[0]-2+a+b, ne[1]-a-b
            if min(rest) < 0:
                continue
            after = ne[0]-1+a, ne[1]-a
            for p in range(n):
                mid = remove[a](x, n, ne, p)
                for r in range(n):
                    pair = remove[b](mid, n, after, r)
                    if rest not in channels:
                        channels[rest] = np.zeros((m, 2, 2, n, n, pair.size))
                    channels[rest][j, a, b, p, r] = pair.ravel()
    h = np.zeros((m, m), complex)
    for x in channels.values():
        # Both orders of each electron pair are included, with the 1/2
        # and both spin factors 1/2 already incorporated in w.
        y = np.einsum('pq,jqa->jpa', w, x.reshape(m, 4*n*n, -1), optimize=True)
        h += x.reshape(m, -1) @ y.reshape(m, -1).T
    return h


def check(name, fitted, mode, backend='cpu', *, g_factor=nist.G_ELECTRON,
          integral_backend='cpu', davidson=False):
    refs, nf = references(name, fitted)
    roots = solve(refs, nf, mode, backend)
    mf = refs[0]._scf
    z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    explicit = pt if mode.startswith('nevpt') else ci
    shifts = [r.e_davidson for r in roots] if davidson else None
    so = explicit.state_interaction(roots, z, shifts=shifts)
    v = spin_spin.integrals(mf.mol, roots[0].mo_coeff, g_factor=g_factor)
    target = pauli(so.states, v)
    other = so.with_spin_spin(coupling='full', g_factor=g_factor)
    result = spin.state_interaction(roots, z, coupling='full', g_factor=g_factor,
                                    backend=integral_backend, davidson=davidson)
    levels = np.linalg.eigvalsh(so.hamiltonian+target)+so.offset
    errors = np.array([np.max(abs(other.ssc-target)), np.max(abs(result.ssc-target)),
                       np.max(abs(result.soc-so.soc)), np.max(abs(result.energies-levels))])
    return roots, z, result, target, errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--model', choices=MODELS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--gpu-integrals', action='store_true')
    args = parser.parse_args()
    for name in args.case or CASES:
        for mode in args.model or MODELS:
            _, _, _, h, diff = check(name, args.fit, mode, 'gpu' if args.gpu else 'cpu',
                                      integral_backend='gpu' if args.gpu_integrals else 'cpu')
            print(name, mode, 'errors', *diff, 'maximum', np.max(abs(h)), flush=True)
