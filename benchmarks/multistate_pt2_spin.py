"""Signed multistate PT2 spin transitions and independent all-M field controls."""

import argparse
from copy import copy

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.fci import cistring
from scipy.linalg import block_diag

from benchmarks import fic_mrci_transitions as ci
from benchmarks import ms_caspt2_transitions as ms
from benchmarks import qd_nevpt_transitions as qd
from benchmarks.caspt2k_orbitals import reference
from benchmarks.mrpt2_transitions import _raw
from electrolites import mrpt2_ref as det
from electrolites import multistate_pt2_spin as spin
from electrolites import somf
from electrolites.isc.soc import _tdm_blocks
from electrolites.mrpt2_multistate import MSCASPT2, QDNEVPT2

MODELS = ('qd-sc', 'qd-fic', *ms.MODELS)


def references(name, fitted):
    """Two singlets and two triplets in the same three-orbital CAS."""
    atom, _, ne, frozen = ci.CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise ArithmeticError('RHF did not converge')
    out = []
    for s in (0, 1):
        mc = mcscf.CASCI(mf, 3, (ne//2+s, ne//2-s))
        mc.canonicalization = False
        if s == 0:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.fcisolver.nroots = 2
        mc.fcisolver.spin = 2*s
        mc.fcisolver.conv_tol = 1.e-14
        mc.kernel(mf.mo_coeff)
        if not np.all(mc.converged):
            raise ArithmeticError('CASCI did not converge')
        out.append(mc)
    return out, frozen


def solve(mc, frozen, model, backend, options=None):
    opts = dict(backend=backend, nfrozen=frozen, h_class='store')
    if model.startswith('qd-'):
        p = QDNEVPT2(mc, contraction=model[3:], **opts, **(options or {}))
    else:
        p = MSCASPT2(mc, conv_tol=1.e-11, **ms.MODELS[model], **opts, **(options or {}))
    p.kernel()
    if not p.converged:
        raise ArithmeticError('multistate solve did not converge')
    return p


def _vectors(p, model, options):
    if isinstance(p, QDNEVPT2):
        return qd._vectors(p)
    return ms._vectors(p, model, options)[1:]


def cutoff(fitted=False):
    """LiH XMS class B with two choices of axes before the metric SVD."""
    refs, nf = references('lih', fitted)
    mc = refs[0]
    solver = solve(mc, nf, 'xms', 'cpu', dict(shift=.2))
    eri = ms.native._integrals(mc)
    original = [reference(mc, dict(nfrozen=0, root=i), eri)[0] for i in range(2)]
    f = np.mean([r.fock for r in original], axis=0)
    u = ms._rotation(original, solver)
    col = sum(x*c for x, c in zip(u[:, 0], mc.ci))
    energy = np.vdot(u[:, 0]**2, mc.e_tot)
    n = f.shape[0]
    a = slice(mc.ncore, mc.ncore+mc.ncas)

    def projectors(rotation):
        child = copy(mc)
        child.mo_coeff = mc.mo_coeff@rotation
        child.e_tot = energy
        child.ci = fci.addons.transform_ci_for_orbital_rotation(
            col, mc.ncas, mc.nelecas, rotation[a, a])
        r = reference(child, dict(nfrozen=0), eri)[0]
        ops = det.class_operators(r.ncore, r.ncas, r.nvir)['B']
        raw, _ = _raw(r, 'B', ops, r.vectors()['B'], 0.)
        _, s, v = np.linalg.svd(raw, full_matrices=False)
        rows = np.array([fci.addons.transform_ci_for_orbital_rotation(
            row.reshape(r.c0.shape), n, r.nelec, rotation.T).ravel() for row in v])
        kept = rows[s**2 > 1.e-6]
        return s[-1]**2, rows.T@rows, kept.T@kept

    canonical = np.eye(n)
    canonical[a, a] = np.linalg.eigh(f[a, a])[1]
    low, full, retained = projectors(np.eye(n))
    high, full2, retained2 = projectors(canonical)
    errors = []
    for active in (False, True):
        h = ms._vectors(solver, 'xms', dict(shift=.2, canonical_active=active))[0]
        errors.append(np.max(abs(h-solver.heff_raw)))
    return np.array([low, high, np.linalg.norm(full-full2),
                     np.linalg.norm(retained-retained2), *errors])


def _targets(vecs, c):
    """Polar SVD, or interpolation over the quadratic state polynomial."""
    n = len(c)

    def elements(t):
        roots = []
        for zero, one, _, u, ne in vecs:
            if t is None:
                l, _, r = np.linalg.svd(zero+one, full_matrices=False)
                x = l@r
            else:
                x = zero+t*one-.5*t*t*(one@one.T@zero)
            shape = tuple(cistring.num_strings(n, k) for k in ne)
            roots.extend((np.ascontiguousarray(v.reshape(shape)), ne) for v in u.T@x)
        g = np.zeros((len(roots), len(roots), 2, 2, n, n))
        for i, (a, na) in enumerate(roots):
            for j, (b, nb) in enumerate(roots):
                for key, x in _tdm_blocks(a, na, b, nb, n).items():
                    g[(i, j)+key] = c@x@c.T
        return g, roots

    full, roots = elements(None)
    t = np.arange(-2., 3.)
    vals = np.array([elements(x)[0] for x in t])
    coef = np.linalg.solve(np.vander(t, increasing=True), vals.reshape(5, -1)).reshape(vals.shape)
    return dict(reference=vals[2], first=coef[:2].sum(0), expanded=coef[:3].sum(0),
                full=full), roots


def _operators(mf, roots, z):
    """Evaluate each projection independently by creation and annihilation."""
    n = mf.mol.nao
    states = []
    for v, ne in roots:
        aa, bb = [cistring.make_strings(range(n), k) for k in ne]
        top = {(int(p)<<n) | int(q): v[i, j] for i, p in enumerate(aa)
               for j, q in enumerate(bb)}
        states.append(top)
        if ne[0]-ne[1] == 2:
            middle = ci._lower(top, n)
            states.extend((middle, ci._lower(middle, n)))
    return ci.operators(mf, states, z)


def check(name, fitted, model, backend='cpu', *, probe=False, options=None):
    refs, frozen = references(name, fitted)
    mf = refs[0]._scf
    if options is None:
        options = {} if model.startswith('qd-') else dict(shift=.2)
    solvers = [solve(mc, frozen, model, backend, options) for mc in refs]
    vecs = [_vectors(p, model, options) for p in solvers]
    return _compare(mf, solvers, vecs, probe)


def _compare(mf, solvers, vecs, probe):
    targets, roots = _targets(vecs, mf.mo_coeff)
    gram = block_diag(*(y@y.T for _, y, *_ in vecs))
    energies = np.concatenate([v[2] for v in vecs])
    if probe:
        z = np.random.default_rng(50).normal(size=(3, mf.mol.nao, mf.mol.nao))
        z = (z-z.transpose(0, 2, 1))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    errors, results = [], {}
    for order, target in targets.items():
        t = results[order] = spin.spin_tensors(solvers, order=order)
        blocks = np.array([[t.transition(i, j).spin_blocks(True) for j in range(len(roots))]
                           for i in range(len(roots))])
        errors.append([np.max(abs(energies-t.e_tot)), np.max(abs(blocks-target)),
                       np.max(abs(gram-t.gram)) if t.gram is not None else 0.])
    soc, mu, zeeman = _operators(mf, roots, z)
    so = results['full'].state_interaction(z)
    u = so.vectors
    diff = np.r_[np.max(errors, axis=0), np.max(abs(so.soc-soc)),
                 np.max(abs(u@so.dipole(np.zeros(3))@u.conj().T-mu)),
                 np.max(abs(u@so.zeeman(np.zeros(3))@u.conj().T-zeeman))]
    return solvers, results, so, z, diff


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=ci.CASES, action='append')
    parser.add_argument('--model', choices=MODELS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--cutoff', action='store_true', help='LiH XMS metric control only')
    args = parser.parse_args()
    if args.cutoff:
        print('input and Fock minima, uncut and cut projector gaps, matrix errors',
              *cutoff(args.fit))
        raise SystemExit
    for name in args.case or ci.CASES:
        for model in args.model or MODELS:
            _, t, so, _, errors = check(name, args.fit, model, 'gpu' if args.gpu else 'cpu',
                                        probe=args.probe)
            print(name, model, 'errors', *errors, 'max_soc', np.max(abs(so.soc)),
                  'overlap', t['full'].gram[0, 1], t['full'].gram[2, 3])
