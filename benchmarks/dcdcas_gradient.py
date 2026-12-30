"""Reoptimized energy and finite-field checks of DCD-CAS(2) gradients."""
import argparse

import numpy as np
from pyscf import ao2mo, fci, gto, mcscf, scf

from electrolites.dcdcas import dcdcas2
from electrolites.dcdcas_grad import response


def reference(atom, basis, ncas, nelecas, *, spin=0, charge=0, nroots=1, weights=None,
              field=None, eri=None, metric=None, previous=None, initial_active=None,
              initial_mo=None, refine=False, auxbasis=None, metric_cutoff=None):
    """Tightly converge an independent molecular reference, coordinates in bohr."""
    mol = gto.M(atom=atom, unit='Bohr', basis=basis, charge=charge, spin=spin, verbose=0)
    mf = scf.RHF(mol)
    if auxbasis is not None:
        from pyscf import df
        mf = mf.density_fit(auxbasis=auxbasis)
        if metric_cutoff is not None:
            # Deliberate truncation to exercise the moving retained space.
            fit = mf.with_df
            fit.auxmol = df.addons.make_auxmol(mol, auxbasis)
            fit._cderi = df.incore.cholesky_eri(mol, auxmol=fit.auxmol,
                                               decompose_j2c='eig', lindep=metric_cutoff)
    if field is not None:
        h = mf.get_hcore() + field
        mf.get_hcore = lambda *args: h
    if eri is not None:
        mol.incore_anyway = True
        mf._eri = ao2mo.restore(8, mol.intor('int2e') + eri, mol.nao)
    if metric is not None:
        s = mf.get_ovlp() + metric
        mf.get_ovlp = lambda *args: s
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('HF failed')
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    if spin == 0:
        mc.fcisolver = fci.direct_spin0.FCI(mol)
    if nroots > 1:
        mc.state_average_([1./nroots] * nroots if weights is None else weights)
    mc.conv_tol = 1.e-12
    mc.conv_tol_grad = 1.e-9
    mc.ah_lindep = 1.e-21
    mc.ah_conv_tol = 1.e-18
    mc.ah_start_tol = 1.e-7
    mc.fcisolver.conv_tol = 1.e-16
    mc.fcisolver.lindep = 1.e-26
    mc.fcisolver.conv_tol_residual = 1.e-13
    mc.max_cycle_macro = 200
    guess = None
    if previous is None and initial_active is not None:
        guess = mcscf.sort_mo(mc, mf.mo_coeff, list(initial_active))
    if previous is None and initial_mo is not None:
        c = np.asarray(initial_mo)
        v, u = np.linalg.eigh(c.T @ mf.get_ovlp() @ c)
        guess = c @ (u / np.sqrt(v)) @ u.T
    if previous is not None:
        if metric is not None:
            c = previous.mo_coeff
            v, u = np.linalg.eigh(c.T @ s @ c)
            guess = c @ (u / np.sqrt(v)) @ u.T
        else:
            guess = mcscf.project_init_guess(mc, previous.mo_coeff, prev_mol=previous.mol)
    mc.kernel(guess)
    if mc.converged and refine:
        # A second orbital solve for the shallow single-state H2O minimum.
        mc.conv_tol_grad = 1.e-11
        mc.ah_conv_tol = 1.e-24
        mc.ah_lindep = 1.e-28
        mc.ah_start_tol = 1.e-12
        mc.kernel(mc.mo_coeff, mc.ci)
    if not mc.converged:
        raise RuntimeError('CASSCF failed')
    return mc


WATER = dict(atom='O 0 0 0; H 0.1 1.45 1.1; H 0 -1.63 1.3', basis='sto-3g', ncas=3, nelecas=4)
# Rounded, nonorthogonal starting orbitals for the lower single-state
# solution. Generated once with the PySCF AH optimizer (level shift 0.03).
# They only select the branch. All points undergo a full orbital and CI solve.
WATER_GUESS = [
    [ 1.001, -0.044,  0.000, -0.005,  0.223,  0.077,  0.092],
    [-0.005,  0.055,  0.000, -0.054, -1.002, -0.465, -0.615],
    [ 0.001,  0.037,  0.998,  0.006,  0.016,  0.000, -0.048],
    [ 0.003,  0.415, -0.035, -0.447,  0.074,  0.644, -0.694],
    [ 0.012,  0.503, -0.044,  0.497,  0.293, -0.521, -0.529],
    [-0.004,  0.536,  0.000, -0.096,  0.070, -0.020,  1.147],
    [-0.005, -0.044,  0.000,  0.569, -0.009,  1.023, -0.029],
]
CASES = {
    'lih': dict(atom='Li 0 0 0; H 0 0 4.4', basis='6-31g', ncas=2, nelecas=2),
    'sa': dict(atom='Li 0 0 0; H 0 0 4.4', basis='6-31g', ncas=2, nelecas=2, nroots=2),
    'ch2': dict(atom='C 0 0 0; H 0 1.6 1.15; H 0 -1.6 1.1', basis='sto-3g', ncas=2, nelecas=2),
    'beh': dict(atom='Be 0 0 0; H 0 .2 2.6; H .1 0 -2.8', basis='sto-3g', ncas=3,
                nelecas=3, spin=1, charge=1),
    'nh2': dict(atom='N 0 0 0; H 0 1.6 1.15; H 0 -1.6 1.1', basis='sto-3g', ncas=3,
                nelecas=3, spin=1),
    'nh2-large': dict(atom='N 0 0 0; H 0 1.6 1.15; H 0 -1.6 1.1', basis='cc-pvdz', ncas=5,
                      nelecas=5, spin=1),
    'triplet': dict(atom='C 0 0 0; H 0 1.6 1.15; H 0 -1.6 1.1', basis='sto-3g', ncas=2,
                    nelecas=2, spin=2),
    'n2': dict(atom='N 0 0 0; N 0 0 2.2', basis='6-31g', ncas=6, nelecas=6),
    'water': dict(WATER, nroots=2),
    'water-min': dict(WATER, initial_mo=WATER_GUESS, refine=True),
    'water-saddle': dict(WATER, initial_active=(3, 5, 6)),
    'h4': dict(atom='H 0 0 0; H 0 .12 1.5; H 0 2.9 0; H .25 3.0 1.8', basis='sto-3g',
               ncas=4, nelecas=4),
}


def finite_difference(energy, step):
    def central(h):
        return (energy(h) - energy(-h)) / (2. * h)
    coarse, fine = central(step), central(.5 * step)
    return np.array([coarse, fine, (4. * fine - coarse) / 3.])


def ground(mc, options):
    return next(iter(dcdcas2(mc, **options).blocks.values())).e_tot[0]


def state_energy(mc, options, root, anchor):
    result = dcdcas2(mc, density_fit=getattr(mc, 'with_df', None), **options)
    anchor.check(result, root)
    return next(iter(result.blocks.values())).e_tot[root]


def geometry(case, options, *, root=0, components=None, device='cpu', step=.002):
    """Analytic components and errors, each displaced calculation reoptimized."""
    mc = reference(**case)
    mol = mc.mol
    r = response(mc, root=root, device=device, density_fit=getattr(mc, 'with_df', None), **options)
    grad = r.gradient()
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    if components is None:
        components = list(np.ndindex(grad.shape))
    errors = []
    for atom, xyz in components:
        def energy(h):
            coords = mol.atom_coords()
            coords[atom, xyz] += h
            displaced = dict(case, atom=list(zip(symbols, coords)))
            m = reference(**displaced, previous=mc)
            if case.get('auxbasis') and m.with_df.get_naoaux() != mc.with_df.get_naoaux():
                raise ValueError('auxiliary rank changed at displacement')
            return state_energy(m, options, root, r.anchor)
        errors.append(finite_difference(energy, step) - grad[atom, xyz])
    return r, grad, np.asarray(errors)


def dipole(case, options, *, root=0, axis=2, step=1.e-4):
    """Independent uniform-field response including the nuclear contribution."""
    mc = reference(**case)
    mol = mc.mol
    op = mol.intor_symmetric('int1e_r', comp=3)[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]

    def energy(h):
        return state_energy(reference(**case, field=-h*op, previous=mc),
                            options, root, r.anchor) + h*nuc
    r = response(mc, root=root, density_fit=getattr(mc, 'with_df', None), **options)
    return r.dipole()[axis], finite_difference(energy, step) - r.dipole()[axis]


def fitted_terms(case, options, *, root=1, atom=1, axis=2, step=.002):
    """Separate finite changes of the primary, auxiliary and metric centres.

    Contract each fitted ERI with the fixed relaxed MO pair derivative.
    In the frozen-projector control, vary the metric in the *original*
    retained basis to quantify the missing cross-space term.
    """
    from pyscf import df

    mc = reference(**case)
    r = response(mc, root=root, density_fit=mc.with_df, **options)
    actual = {k: t[0, axis] for k, t in r.df_terms([atom]).items()}
    mol, aux, rank = mc.mol, mc.with_df.auxmol, mc.with_df.get_naoaux()
    keep = np.linalg.eigh(aux.intor('int2c2e'))[1][:, -rank:]

    def value(delta, part):
        coords = mol.atom_coords()
        coords[atom, axis] += delta
        displaced = mol.set_geom_(coords, unit='Bohr', inplace=False)
        moved = df.addons.make_auxmol(displaced, mc.with_df.auxbasis)
        basis = displaced if part == 'primary' else mol
        fit = moved if part == 'auxiliary' else aux
        metric = (moved if part in ('metric', 'fixed') else aux).intor('int2c2e')
        b = df.incore.aux_e2(basis, fit).transpose(2, 0, 1)
        b = (r.mo_coeff.T @ b @ r.mo_coeff).reshape(aux.nao, -1)
        if part == 'fixed':
            p = keep
        elif rank < aux.nao:
            vals, u = np.linalg.eigh(metric)
            if np.count_nonzero(vals > case['metric_cutoff']) != rank:
                raise ValueError('rank changed in the metric perturbation')
            p = u[:, -rank:]
        else:
            p = np.eye(rank)
        bp = p.T @ b
        eri = bp.T @ np.linalg.solve(p.T @ metric @ p, bp)
        return float((r.two * eri.reshape(r.two.shape)).sum())

    errors = {key: finite_difference(lambda delta: value(delta, key), step) - v
              for key, v in actual.items()}
    frozen = finite_difference(lambda delta: value(delta, 'fixed'), step)[-1]
    return actual, errors, frozen - actual['metric']


def explicit_h4(mc, *, difference_dedicated, order, root=0, cutoff=None):
    """All 36 determinants in H4, one inactive, two active, one virtual.

    No DCD-CAS(2) solver, canonical Fock orbitals, pole decomposition,
    spin selection routines or analytic-response code enter this energy.
    """
    from electrolites.mrpt2_ref import FullSpace, embed_ci

    c = mc.mo_coeff
    assert c.shape == (4, 4) and mc.ncore == 1 and mc.ncas == 2
    sp = FullSpace(4, (2, 2))
    h = c.T @ mc.get_hcore() @ c
    fit = getattr(mc, 'with_df', None)
    if fit is None:
        eri = mc._scf._eri
        if eri is None:
            eri = mc.mol.intor('int2e')
        g = ao2mo.incore.full(eri, c, compact=False).reshape((4,) * 4)
    else:
        # Use raw integrals and solve in the AO pair basis. No stored
        # fitting factors or MO integral builder enter this reference.
        from pyscf import df

        b = df.incore.aux_e2(mc.mol, fit.auxmol).reshape(16, -1)
        v = fit.auxmol.intor('int2c2e')
        if cutoff is not None:
            values, vectors = np.linalg.eigh(v)
            keep = vectors[:, values > cutoff]
            if keep.shape[1] != fit.get_naoaux():
                raise ValueError('unexpected retained rank in the H4 reference')
            b, v = b @ keep, keep.T @ v @ keep
        eri = (b @ np.linalg.solve(v, b.T)).reshape((4,) * 4)
        g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, c, c, c, c, optimize=True)
    # Three orthonormal singlets in the four-dimensional CASCI space.
    basis = [np.diag([1., 0.]), np.diag([0., 1.]), np.fliplr(np.eye(2))/np.sqrt(2.)]
    cas = np.array([embed_ci(ci, 1, 2, (1, 1), 4)[0] for ci in basis])
    kas = cas.reshape(3, -1)
    outside = np.flatnonzero(~kas.any(axis=0))
    eye = np.eye(36).reshape(36, 6, 6)
    full = sp.apply_2e(h, g, eye).reshape(36, 36)
    hcas = kas @ full @ kas.T
    e, u = np.linalg.eigh(hcas)
    states = u.T @ kas
    dm = np.zeros((4, 4))
    for k, w in enumerate(getattr(mc.fcisolver, 'weights', [1.])):
        dm += w * fci.direct_spin1.make_rdm1(states[k], 4, (2, 2))
    f = h + np.einsum('pqrs,rs->pq', g, dm) - .5*np.einsum('prqs,rs->pq', g, dm)
    eff = h + 2 * g[:, :, 0, 0] - g[:, 0, 0, :]
    a = slice(1, 3)
    h0 = np.diag([f[0, 0], 0., 0., f[3, 3]])
    h0[a, a] = eff[a, a]
    g0 = np.zeros_like(g)
    g0[a, a, a, a] = g[a, a, a, a]
    dyall = sp.apply_2e(h0, g0, eye).reshape(36, 36)
    d = (dyall[np.ix_(outside, outside)]
         - (states[0] @ dyall @ states[0]) * np.eye(len(outside)))
    v = full[outside] @ kas.T
    hdd = hcas.copy()
    if difference_dedicated:
        # The ij->ab channel is projected out of D and contributes
        # the common second-order energy with the closed-shell gap.
        occ = (np.diag(sp.apply(3, 3, eye).reshape(36, 36))
               - np.diag(sp.apply(0, 0, eye).reshape(36, 36)))[outside]
        drop = occ == 2
        hdd -= v[drop].T @ v[drop] / (2 * (f[3, 3] - f[0, 0]))
        v, d = v[~drop], d[np.ix_(~drop, ~drop)]
    x = np.linalg.solve(d, v)
    level, rot = np.linalg.eigh(hdd - v.T @ x)
    vector = rot[:, root]
    delta = vector @ hcas @ vector - e[0]
    total = level[root] + mc.mol.energy_nuc()
    for k in range(1, order + 1):
        x = np.linalg.solve(d, x)
        total -= delta**k * (vector @ v.T @ x @ vector)
    return total


def fitted_h4(*, root=1, dedicated=True, cutoff=None, step=.002):
    """Compare a hydrogen z derivative with a full-space determinant calculation."""
    case = dict(CASES['h4'], ncas=2, nelecas=2, refine=True,
                auxbasis='weigend', metric_cutoff=cutoff)
    mc = reference(**case)
    options = dict(difference_dedicated=dedicated, order=2, root=root)
    r = response(mc, density_fit=mc.with_df, **options)
    g = r.gradient([1])[0, 2]

    def energy(delta):
        coords = mc.mol.atom_coords()
        coords[1, 2] += delta
        geom = dict(case, atom=[('H', xyz) for xyz in coords])
        trial = reference(**geom, previous=mc)
        if trial.with_df.get_naoaux() != mc.with_df.get_naoaux():
            raise ValueError('auxiliary rank changed in the explicit H4 check')
        return explicit_h4(trial, cutoff=cutoff, **options)

    return r.e_tot - explicit_h4(mc, cutoff=cutoff, **options), g, finite_difference(energy, step) - g


def integral_check(*, dedicated=True, step=2.e-4, root=0, order=2, refine=False):
    """Reoptimize H4 for independent random dh, dERI and dS perturbations."""
    case = dict(CASES['h4'], ncas=2, nelecas=2, refine=refine)
    mc = reference(**case)
    options = dict(difference_dedicated=dedicated, order=order, root=root)
    r = response(mc, **options)
    c = r.mo_coeff
    rng = np.random.default_rng(378)
    x = rng.normal(size=(4, 4))
    h = .5 * (x + x.T)
    y = rng.normal(size=(4, 4))
    s = .5 * (y + y.T)
    g = ao2mo.restore(1, rng.normal(size=55), 4)
    fields = {'field': h, 'eri': g, 'metric': s}
    vals = (np.sum(r.one * (c.T @ h @ c)),
            np.einsum('ijkl,pi,qj,rk,sl,pqrs->', r.two, c, c, c, c, g, optimize=True),
            np.sum(r.overlap * (c.T @ s @ c)))
    errors = []
    for (key, op), analytic in zip(fields.items(), vals):
        def energy(t):
            m = reference(**case, previous=mc, **{key: t * op})
            return explicit_h4(m, **options)
        errors.append(finite_difference(energy, step) - analytic)
    return r.e_tot - explicit_h4(mc, **options), np.asarray(vals), np.array(errors)


def avoided_crossing(radius, device='cpu', root=0):
    """Two-singlet LiF. Use saved orbitals only to select the active branch."""
    from benchmarks.dcdcas import load, reference as archived

    prev, _ = archived(load()[f'LiF {radius:.1f} bohr'])
    case = dict(basis='def2-svp', ncas=2, nelecas=2, nroots=2)

    def molecule(r, start):
        return reference(atom=f'Li 0 0 0; F 0 0 {r:.12f}', previous=start, **case)

    mc = molecule(radius, prev)
    weight = dcdcas2(mc).blocks[0.].coeff[root, root]**2
    states = [response(mc, root=root, order=k, device=device) for k in range(3)]
    gradients = [state.gradient([1])[0, 2] for state in states]

    def energy(h):
        m = molecule(radius + h, mc)
        return np.array([state_energy(m, dict(order=k), root, states[k].anchor)
                         for k in range(3)])
    return weight, np.array(gradients), finite_difference(energy, .004) - gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='use CUDA for the analytic gradient')
    parser.add_argument('--root', type=int, default=0, help='zero-based dressed root')
    parser.add_argument('--refine', action='store_true', help='tighten every orbital solution')
    parser.add_argument('--auxbasis', help='use the same DF basis on every geometry')
    parser.add_argument('--metric-cutoff', type=float, help='truncate the Coulomb metric explicitly')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=['sa', 'ch2', 'beh', 'nh2'])
    parser.add_argument('--integrals', action='store_true',
                        help='also check fields and H4 or the individual fitted terms on CPU')
    parser.add_argument('--lif', action='store_true', help='check strong mixing near the crossing')
    parser.add_argument('--single-component', action='store_true',
                        help='check atom 1, z at 0.004 and 0.002 bohr')
    args = parser.parse_args()
    if args.metric_cutoff is not None and not args.auxbasis:
        parser.error('--metric-cutoff requires --auxbasis')
    if args.lif and args.auxbasis:
        parser.error('the LiF crossing control uses exact integrals')
    device = 'gpu' if args.gpu else 'cpu'
    if args.lif:
        for radius in (7., 7.5, 8.):
            print('LiF', radius, 'weight, derivatives and errors',
                  avoided_crossing(radius, device, args.root))
    for name in args.cases:
        freeze = 2 if name == 'n2' else int(name.startswith('water') or name in ('ch2', 'nh2-large'))
        options = dict(order=2, nfrozen=freeze,
                       difference_dedicated=name != 'beh')
        axes = [(1, 2)] if args.single_component else None
        step = .004 if axes else .002
        case = dict(CASES[name], refine=True) if args.refine else CASES[name]
        if args.auxbasis:
            case = dict(case, auxbasis=args.auxbasis, metric_cutoff=args.metric_cutoff)
        r, g, err = geometry(case, options, root=args.root, device=device, components=axes, step=step)
        print(name, r.e_tot, r.diagnostics)
        print('gradient', g)
        print(f'max |error|, {step}, {step/2} bohr and Richardson', abs(err).max(axis=0))
        if args.integrals:
            print('mu_z, errors', dipole(case, options, root=args.root))
            if args.auxbasis:
                print('df terms, errors, frozen projector', fitted_terms(case, options, root=args.root))
    if args.integrals and not args.auxbasis:
        for dd in (False, True):
            print('H4, dedicated', dd, 'energy delta, dh / dERI / dS, errors',
                  integral_check(dedicated=dd, root=args.root, refine=args.refine,
                                 step=1.e-4 if args.refine else 2.e-4))


if __name__ == '__main__':
    main()
