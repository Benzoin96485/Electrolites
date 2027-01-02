"""Independent finite-coupling determinants for truncated FIC-NEVPT transitions.

Run python -m benchmarks.fic_nevpt_transitions [--case beh2] [--fit] [--probe] [--gpu].
The reference uses an all-electron SVD space even for frozen-core calculations.
"""
import argparse
from types import SimpleNamespace

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.fci import cistring

from benchmarks import fic_mrci_transitions as ci
from benchmarks.fic_mrci_response import Comparison
from benchmarks.fic_nevpt_field import _coefficients, _point
from benchmarks.fic_nevpt_shared import axes
from electrolites import fic_nevpt_spin as spin
from electrolites import fic_nevpt_transitions as det
from electrolites import somf
from electrolites.fic_nevpt import fic_nevpt

# (energy order, include Rayleigh-Schroedinger terms, use shared axes)
MODELS = {
    'lih': [(2, False, False), (3, True, False)],
    'beh2': [(4, False, False), (5, True, True)],
    'water': [(6, True, False), (7, False, True)],
}


def references(name, fitted, shared, *, rotated=True):
    if not shared:
        return [(c, c.mc, c.options['root'], None)
                for c in ci.references(name, fitted, rotated=rotated)]
    atom, na, ne, frozen = ci.CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    singlet = fci.direct_spin0.FCISolver(mol)
    singlet.nroots, singlet.spin = 2, 0
    triplet = fci.direct_spin1.FCISolver(mol)
    triplet.spin = 2
    singlet.conv_tol = triplet.conv_tol = 1.e-14
    mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, na, ne),
                                          [singlet, triplet], [.50, .28, .22])
    mc.canonicalization = False
    mc.kernel(mf.mo_coeff)
    if not mf.converged or not np.all(mc.converged):
        raise ArithmeticError('unconverged state-averaged reference')
    out = []
    for i, total_spin in enumerate((0, 0, 1)):
        pair = (ne//2+total_spin, ne//2-total_spin)
        child = SimpleNamespace(mol=mol, _scf=mf, ncore=mc.ncore, ncas=na, nelecas=pair,
                                ci=mc.ci[i], mo_coeff=mc.mo_coeff, get_hcore=mc.get_hcore,
                                with_df=mc.with_df if fitted else None)
        control = Comparison(child, nfrozen=frozen)
        out.append((control, mc, i, axes(mc, control.g)))
    return out


def _dyall(control, mean):
    """Explicit all-electron H_D, including the uncontracted reference."""
    mc, opt, c = control.mc, control.options, control.mc.mo_coeff
    sp, x, _ = control.basis
    h = c.T @ control.h @ c
    g = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, control.g, optimize=True)

    def fock(d):
        return h+np.einsum('pqrs,rs->pq', g, d)-.5*np.einsum('prsq,rs->pq', g, d)

    active = slice(mc.ncore, mc.ncore+mc.ncas)
    hd, gd, dm = np.zeros_like(h), np.zeros_like(g), np.zeros_like(h)
    dm[:mc.ncore, :mc.ncore] = 2.*np.eye(mc.ncore)
    hd[active, active] = fock(dm)[active, active]
    gd[(active,)*4] = g[(active,)*4]
    v = mc.ci[opt['root']] if isinstance(mc.ci, (list, tuple)) else mc.ci
    dm[active, active] = fci.direct_spin1.make_rdm1(v, mc.ncas, mc.nelecas)
    target = fock(dm)
    for part in (slice(opt['nfrozen'], mc.ncore), slice(active.stop, None)):
        block = target[part, part]
        if mean is not None:
            u = np.linalg.eigh(mean[part, part])[1]
            block = (u*np.diag(u.T @ block @ u)) @ u.T
        hd[part, part] = block
    dx = sp.apply_2e(hd, gd, x.reshape(-1, sp.na, sp.nb))
    d = x @ dx.reshape(x.shape).T
    return d[1:, 1:]-d[0, 0]*np.eye(len(d)-1)


def _state(control, mean, order, normalized):
    """Contour-extract the external amplitudes, then independently normalize."""
    mc = control.mc
    sp, x, _ = control.basis
    h = control.central[0]
    e0, h = h[0, 0]+mc.mol.energy_nuc(), h-h[0, 0]*np.eye(len(h))
    d = _dyall(control, mean)
    radius = .32
    samples, energies = [], []
    for z in radius*np.exp(2j*np.pi*np.arange(32)/32):
        _, w = _point(h, d, z, normalized)
        samples.append(w)
        energies.append(z*h[0, 1:] @ w)
    terms = _coefficients(energies, radius, order)
    terms[0] += e0
    y = np.r_[1., _coefficients(samples, radius, order//2)[1:].sum(0)]
    y /= np.linalg.norm(y)
    coeff = (y @ x).reshape(sp.na, sp.nb)
    change = mc.mo_coeff.T @ mc._scf.get_ovlp() @ mc._scf.mo_coeff
    coeff = fci.addons.transform_ci_for_orbital_rotation(coeff, sp.norb, sp.nelec, change)
    alpha, beta = [cistring.make_strings(range(sp.norb), k) for k in sp.nelec]
    state = {(int(a) << sp.norb) | int(b): coeff[i, j]
             for i, a in enumerate(alpha) for j, b in enumerate(beta)}
    return SimpleNamespace(terms=terms, state=state, c0=y[0]**2, rayleigh=e0+y @ h @ y)


def check(name, fitted, model, backend='cpu', probe=False, *, contracted=False):
    order, norm, shared = model
    inputs = references(name, fitted, shared, rotated=not contracted)
    operators = spin if contracted else det
    roots, refs = [], []
    for control, mc, root, mean in inputs:
        r = fic_nevpt(mc, order=order, root=root, nfrozen=control.options['nfrozen'],
                      renormalize=norm, backend=backend, density_fit=control.fit,
                      external_fock='shared-diagonal' if shared else 'state')
        if r.dimension != len(control.basis[1])-1:
            raise ArithmeticError('inconsistent determinant space')
        roots.append(r)
        refs.append(_state(control, mean, order, norm))
    mf = inputs[0][0].mc._scf
    c = mf.mo_coeff
    errors = []
    for r, a in zip(roots, refs):
        energy = np.r_[r.e_ref, 0., r.energies[2:]]
        errors.append([np.max(abs(energy-a.terms)), abs(r.c0-a.c0)])
    pairs = []
    for i in range(3):
        for j in range(3):
            pair = operators.transition(roots[i], roots[j])
            ov, g = ci.blocks(refs[i].state, refs[j].state, len(c))
            pairs.append([abs(ov-pair.overlap), np.max(abs(c @ g @ c.T-pair.spin_blocks(True)))])
    if probe:
        a = np.random.default_rng(235).normal(size=(3, len(c), len(c)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    so, soc = ci.soc_test(mf, refs[0].state, refs[2].state, [roots[0], roots[2]], z,
                          solve=operators.state_interaction)
    return roots, refs, so, z, np.r_[np.max(errors, axis=0), np.max(pairs, axis=0), soc]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=MODELS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--contracted', action='store_true',
                        help='use contracted spin tensors in a shared orbital partition')
    args = parser.parse_args()
    for case in args.case or MODELS:
        for model in MODELS[case]:
            roots, refs, _, _, errors = check(case, args.fit, model,
                                              'gpu' if args.gpu else 'cpu', args.probe,
                                              contracted=args.contracted)
            sep = max(abs(r.e_tot-a.rayleigh) for r, a in zip(roots, refs))
            op = spin if args.contracted else det
            print(case, model, 'singlet overlap', op.transition(*roots[:2]).overlap,
                  'energy vs Rayleigh', sep, 'errors', errors.tolist(), flush=True)
            if np.max(errors) > 1.e-8:
                raise ArithmeticError('inconsistent FIC-NEVPT transitions')
