"""Reoptimized ct-MC-PDFT geometries, finite fields and isolated grid terms."""
import argparse
import copy
from types import SimpleNamespace

import numpy as np
from pyscf import dft
from pyscf.grad import rks

from benchmarks._ct_nh2 import short_bond
from benchmarks.dcdcas_gradient import CASES as _CASES, finite_difference, reference
from electrolites import ct_mcpdft
from electrolites.ct_mcpdft_grad import ci_response, response

# Root energies are not stationary in CASSCF parameters. Tighten the
# orbital solve at both the center and every displaced point.
CASES = {name: dict(value, refine=True) for name, value in _CASES.items()}
# The internal derivative table uses the shorter-bond solution.
# The native scan separately uses the longer bond at the same geometry.
CASES['nh2']['initial_mo'] = short_bond()
CASES.update({
    'h2': dict(atom='H 0 0 0; H 0 0 1.6', basis='6-31g', ncas=1, nelecas=2, refine=True),
    'ion': dict(atom='H 0 0 0; H 0 0 2.1', basis='6-31g', ncas=1, nelecas=1,
                spin=1, charge=1, refine=True),
    'unequal': dict(CASES['sa'], weights=[.7, .3]),
})
MODELS = {
    'lda': dict(functional='ctLDA'),
    'pbe': dict(functional='ctPBE'),
    'pbe0': dict(functional='ctPBE0'),
    'ex': dict(functional='ctPBE0', hybrid='exchange'),
    'sf': dict(functional='ctPBE0', hybrid='spinfree'),
}


def mesh(mol, level, *, build=False):
    grids = dft.gen_grid.Grids(mol)
    grids.level, grids.verbose = level, 0
    if build:
        grids.build()
    return grids


def geometry(case, models, *, level=1, axes=None, step=.002, device='cpu'):
    """Compare all requested models on identical reoptimized geometries."""
    mc = reference(**case)
    mol = mc.mol
    grids = mesh(mol, level, build=True)
    results = [response(mc, grids=grids, device=device, **kw) for kw in models]
    gradients = np.array([r.gradient() for r in results])
    energies = np.array([r.e_tot for r in results])

    def energies_at(point):
        g = mesh(point.mol, level)
        return np.array([ct_mcpdft.energy(point, grids=g, **kw)['e_tot'] for kw in models])

    error = energies - energies_at(mc)
    if axes is None:
        axes = list(np.ndindex(mol.natm, 3))
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    errors = []
    for atom, axis in axes:
        def shifted(h):
            coords = mol.atom_coords()
            coords[atom, axis] += h
            params = dict(case, atom=list(zip(symbols, coords)))
            return energies_at(reference(**params, previous=mc))

        errors.append(finite_difference(shifted, step) - gradients[:, atom, axis])
    return results, gradients, error, np.array(errors).transpose(2, 0, 1)


def finite_field(case, options, *, axis=2, step=.0002, level=1):
    """Compare relaxed dipole and total-energy derivative in a uniform field."""
    mc = reference(**case)
    mol = mc.mol
    op = mol.intor_symmetric('int1e_r', comp=3)[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]

    def shifted(t):
        point = reference(**case, previous=mc, field=-t*op)
        e = ct_mcpdft.energy(point, grids=mesh(point.mol, level), **options)
        return e['e_tot'] + t*nuc

    r = response(mc, grids=mesh(mol, level), **options)
    val = r.dipole()[axis]
    return val, finite_difference(shifted, step) - val


def quadrature(case, options, *, atom=1, axis=2, step=.0002, level=1, linear=False):
    """Move AO centers, points and weights separately, holding MO and CI fixed."""
    mc = reference(**case)
    mol = mc.mol
    method = ci_response if linear else response
    r = method(mc, grids=mesh(mol, level), **options)

    def quadrature_at(m):
        raw = rks.grids_noresponse_cc(mesh(m, level))
        return tuple(np.concatenate(v) for v in zip(*raw))

    coords, weights = quadrature_at(mol)
    if linear:
        from pyscf.fci import direct_spin1
        d1, d2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
        x1, x2 = direct_spin1.make_rdm12(r.ci_vector, mc.ncas, mc.nelecas)
    else:
        dm1s, d2 = ct_mcpdft._state(mc, options.get('state', 0))
        d1 = dm1s.sum(axis=0)
    _, xc, hyb = ct_mcpdft._parse(options['functional'])
    sx = 1.-hyb
    sc = sx if options.get('hybrid', 'mcscf') == 'mcscf' else 1.

    def value(m, points, w):
        tmp = copy.copy(mc)
        tmp.mol = m
        grid = SimpleNamespace(coords=points, weights=w)
        if linear:
            (ex, ec, *_), u, wmat = ct_mcpdft.on_top_xc(
                tmp, mc.mo_coeff, d1, d2, grid, xc, scale_x=sx/sc, potential=True)
            return sx*ex + sc*(ec + np.sum(u*(x1-d1)) + .5*np.sum(wmat*(x2-d2)))
        ex, ec, *_ = ct_mcpdft.on_top_xc(tmp, mc.mo_coeff, d1, d2, grid, xc)
        return sx*ex + sc*ec

    def displaced(h):
        positions = mol.atom_coords()
        positions[atom, axis] += h
        m = mol.set_geom_(positions, unit='Bohr', inplace=False)
        shifted, new_weights = quadrature_at(m)
        return np.array([value(m, coords, weights), value(mol, shifted, weights),
                         value(mol, coords, new_weights)])

    terms = r.grid_basis, r.grid_motion, r.grid_weight
    v = np.array([t[atom, axis] for t in terms])
    return v, finite_difference(displaced, step) - v


def integral_controls(case, options, *, step=2.e-4, level=1, linear=False):
    """Independent AO h, chemists' ERI and metric variations, fixed grid."""
    from pyscf import ao2mo

    mc = reference(**case)
    method = ci_response if linear else response
    r = method(mc, grids=mesh(mc.mol, level), **options)
    c = r.mo_coeff
    n = len(c)
    npair = n*(n+1)//2
    rng = np.random.default_rng(394)
    raw = rng.normal(size=(2, n, n))
    h, s = .5*(raw + raw.swapaxes(1, 2))/n
    g = ao2mo.restore(1, rng.normal(size=npair*(npair+1)//2), n) / npair
    targets = [
        ('field', h, np.sum(r.one * (c.T @ h @ c))),
        ('eri', g, np.einsum('ijkl,pi,qj,rk,sl,pqrs->', r.two, c, c, c, c, g, optimize=True)),
        ('metric', s, np.sum(r.overlap * (c.T @ s @ c))),
    ]
    errors = []
    for label, op, analytic in targets:
        def perturbed(t):
            point = reference(**case, previous=mc, **{label: t*op})
            if linear:
                kw = dict(options)
                k = kw.pop('state', 0)
                return ct_mcpdft.ci_energies(
                    point, grids=mesh(point.mol, level), nroots=k+1, **kw)[0][k]
            return ct_mcpdft.energy(point, grids=mesh(point.mol, level), **options)['e_tot']

        errors.append(finite_difference(perturbed, step) - analytic)
    return np.array([x[2] for x in targets]), np.array(errors)


def real_limit(case, kind, level=1):
    """Compare with PySCF's analytic translated gradients where R <= 1."""
    from pyscf import mcpdft

    mc = reference(**case)
    name = 'tLDA,VWN' if kind == 'LDA' else 'tPBE'
    pdf = mcpdft.CASSCF(mc._scf, name, mc.ncas, mc.nelecas, grids_level=level)
    pdf.conv_tol, pdf.conv_tol_grad, pdf.fcisolver.conv_tol = 1.e-12, 1.e-9, 1.e-14
    pdf.kernel(mc.mo_coeff, mc.ci)
    if not pdf.converged or abs(pdf.e_mcscf - mc.e_tot) > 1.e-9:
        raise RuntimeError('failed to recover the CASSCF reference')
    grad = pdf.nuc_grad_method()
    grad.conv_tol, grad.max_cycle = 1.e-11, 200
    g = grad.kernel()
    r = response(mc, 'ct' + kind, grids=mesh(mc.mol, level))
    if r.diagnostics['fraction_complex'] > 1.e-10:
        raise ValueError('the complex region is populated')
    return r.e_tot - pdf.e_tot, r.gradient() - g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--cases', nargs='+', choices=CASES, default=['lih', 'sa', 'nh2'])
    p.add_argument('--models', nargs='+', choices=MODELS, default=['lda', 'pbe'])
    p.add_argument('--level', type=int, default=1)
    p.add_argument('--step', type=float, default=.002)
    p.add_argument('--single-component', action='store_true')
    p.add_argument('--integrals', action='store_true', help='independent AO integral checks')
    p.add_argument('--real-limit', action='store_true', help='compare with PySCF tLDA, tPBE')
    p.add_argument('--split', action='store_true', help='also test dipole and separate grid terms')
    args = p.parse_args()
    if args.real_limit:
        for name in ('triplet', 'h2', 'ion'):
            for kind in ('LDA', 'PBE'):
                de, dg = real_limit(CASES[name], kind, args.level)
                print(name, kind, 'dE, max dG', de, abs(dg).max())
        return
    device = 'gpu' if args.gpu else 'cpu'
    axes = [(1, 2)] if args.single_component else None
    for case in args.cases:
        options = [dict(MODELS[name], state=i) for i in range(CASES[case].get('nroots', 1))
                   for name in args.models]
        results, grad, de, err = geometry(CASES[case], options, axes=axes, level=args.level,
                                          step=args.step, device=device)
        for i, kw in enumerate(options):
            r = results[i]
            print(case, kw, 'E, dE', r.e_tot, de[i], r.diagnostics)
            print('gradient', grad[i])
            print('maximum errors', abs(err[i]).max(axis=0), flush=True)
            if args.integrals:
                print('h, ERI, overlap', integral_controls(CASES[case], kw, level=args.level))
            if args.split:
                print('basis, points, weights', quadrature(CASES[case], kw, level=args.level))
                print('dipole', finite_field(CASES[case], kw, level=args.level), flush=True)


if __name__ == '__main__':
    main()
