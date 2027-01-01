"""CVS-IP windows from explicit determinants, native packing and four K edges.

python -m benchmarks.adc_cvs_ip_window --tiny [--gpu]
python -m benchmarks.adc_cvs_ip_window --prefix [--gpu]
python -m benchmarks.adc_cvs_ip_window --derivatives [--gpu]
python -m benchmarks.adc_cvs_ip_window --cfour DIR [--gpu]
"""
import argparse
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_charged as ions, radc_grad, uadc_grad
from . import adc_charged as control, adc_df, radc_cvs, uadc, uadc_cvs, uadc_cvs_x2c
from . import radc_grad as rhf, uadc_grad as uhf


def model(unrestricted):
    """Nonprefix valence-hole selections exercise the projection algebra."""
    if unrestricted:
        return uhf.radical(), uhf.reference, ((1, 3), (3,)), ((0, 6), (0, 1))
    return rhf.water(), rhf.reference, (1, 3), (0, 4)


def tiny(unrestricted, fit, corr, both, *, gpu=False, solver='auto', complete=True):
    mol, reference, core, frozen = model(unrestricted)
    mf = reference(mol, jk=not fit)[0]
    eri = adc_df.ao_fit(mol) if fit else mol.intor('int2e')
    exact = control.full(mf, 'ip', frozen, eri, core=core, corr=corr, both=both)
    n = len(exact.energy) if complete else 3
    a = ions.solve(mf, 'ip', n, frozen=frozen, auxbasis=adc_df.RI if fit else None, gpu=gpu,
                   core_orbitals=core, correlate_core=corr, include_double_core=both, solver=solver)
    assert a.dimension == len(exact.energy) and a.core_orbitals == core
    assert a.rank_check['counts']['cvs']
    assert (a.correlate_core, a.include_double_core) == (corr, both)
    if unrestricted:
        data = uadc_cvs.spin_orbital(mf, core, frozen, ao_eri=eri,
                                     correlate_core=corr, include_double_core=both)
        rows = data.rows
        assert_allclose(data.matrix @ a.U[rows], a.U[rows]*a.E, atol=1.e-9, rtol=0.)
        for t, x in zip(data.transition, a.X):
            assert_allclose(t @ a.U[rows], x, atol=1.e-10, rtol=0.)
    else:
        occ = [i for i in np.flatnonzero(mf.mo_occ) if i not in frozen]
        rows = [i for i, k in enumerate(occ) if k in core]
        rows.extend(len(occ)+idx for idx, (_, i, j) in
                    enumerate(product(range(a._nvir), occ, occ))
                    if (i in core)+(j in core) in ((1, 2) if both else (1,)))
    assert_array_equal(a.configuration_indices, rows)
    assert not np.any(np.delete(a.U, rows, axis=0))
    return dict(uhf=unrestricted, fit=fit, gpu=gpu, corr=corr, both=both, roots=len(a.E),
                dimension=a.dimension, **control.errors(mf, a, exact))


def prefix(case, *, gpu=False, solver='auto'):
    """Reconstruct all moments from native PySCF cc/cv/vc coordinates."""
    if case == 'water':
        mf = radc_cvs.reference()
        ncvs, n = 1, 2
        packed, _ = radc_cvs.degenerate_ip(mf)
        dx = mf.mo_coeff @ packed.x.T
        exact = SimpleNamespace(energy=packed.energy, mp2=packed.mp2, dyson=np.stack((dx, dx)))
    else:
        atom, spin, ncvs = dict(nh2=(uadc.NH2, 1, 1), ch2=(uadc.CH2, 2, 1),
                                co=(uadc_cvs.CO, 0, 2))[case]
        mf = uadc.reference(atom, spin)
        reference, _ = uadc.explicit(mf, 'ip', None)
        packed = uadc_cvs.native_dense(reference, ncvs)
        n = len(packed.E) if solver == 'auto' else 3
        exact = SimpleNamespace(energy=packed.E, mp2=reference.e_corr,
                                dyson=control._ao(mf, ((), ()), packed.X))
    a = ions.solve(mf, 'ip', n, ncvs=ncvs, gpu=gpu, solver=solver)
    if case == 'water':
        assert a.window_sizes == (2, 3)
        assert a.pole_groups[-1].indices == (1, 2)
    return dict(name=case, gpu=gpu, roots=len(a.E), windows=a.window_sizes,
                **control.errors(mf, a, exact))


def closed(corr, both, *, gpu=False):
    """One spatial K edge equals a pair of opposite-spin UHF poles."""
    mf = radc_cvs.reference()
    args = dict(ncvs=1, correlate_core=corr, include_double_core=both, gpu=gpu)
    a = ions.solve(mf, 'ip', **args)
    b = ions.solve(mf.to_uhf(), 'ip', **args)
    assert a.window_sizes == (1,) and b.window_sizes == (1, 2)
    assert set(b.spin_channels) == {'alpha', 'beta'}
    assert_allclose(b.E, a.E[0], atol=1.e-10, rtol=0.)
    assert_allclose(b.P, a.P[0]/2., atol=1.e-10, rtol=0.)
    for order in (0, 1):
        assert_allclose(a.pole_groups[0].density(order), b.pole_groups[0].density(order),
                        atol=1.e-9, rtol=0.)
    w = a.one_hole_weights()
    assert w.shape == (1, 1)
    for spin, rows in zip(('alpha', 'beta'), b.one_hole_weights()):
        assert rows.shape == (1, 2)
        expected = np.where(np.asarray(b.spin_channels) == spin, w[0, 0], 0.)
        assert_allclose(rows[0], expected, atol=1.e-10, rtol=0.)
    gamma = .2
    center = a.E[0]*HARTREE2EV
    grid = center+np.array([0., gamma, 2*gamma, -gamma])
    lines = a.P[0]*gamma/np.pi/((grid-center)**2+gamma**2)
    for obj in (a, b):
        assert_allclose(obj.spectrum(grid, 2*gamma), lines, atol=1.e-9, rtol=0.)
    for spin in ('alpha', 'beta'):
        assert_allclose(b.spectrum(grid, 2*gamma, spin=spin), lines/2., atol=1.e-9, rtol=0.)


def satellite(fit, *, gpu=False):
    """The CO carbon-only satellite includes 4 spatial or 12 spin-orbital roots."""
    mf = radc_cvs.reference(uadc_cvs.CO)
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    args = dict(max_roots=16, auxbasis=adc_df.RI if fit else None, gpu=gpu)
    u = mf.to_uhf()
    r = ions.solve(mf, 'ip', 3, core_orbitals=(1,), **args)
    s = ions.solve(u, 'ip', 3, core_orbitals=((1,), (1,)), **args)
    assert r.window_sizes == (3, 5) and s.window_sizes == (3, 14)
    for obj, model, frozen in ((r, mf, ()), (s, u, ((), ()))):
        exact = control.full(model, 'ip', frozen, eri, core=obj.core_orbitals)
        control.errors(model, obj, exact)
        assert np.ptp(obj.pole_groups[-1].energies) < 1.e-10
    for left, right in zip(r.pole_groups, s.pole_groups, strict=True):
        assert_allclose(left.pole_strength, right.pole_strength, atol=1.e-10, rtol=0.)
        assert_allclose(left.density(), right.density(), atol=1.e-10, rtol=0.)
    assert 1.e-6 < r.pole_groups[-1].pole_strength < 1.e-4
    # An oxygen hole is permitted in both positions if the prefix is enlarged.
    combined = ions.solve(mf, 'ip', ncvs=2, **args)
    assert combined.dimension > r.dimension
    assert r.E[0]-combined.E[0] > 1.e-8


def derivative(unrestricted, fit, corr, both, *, gpu=False):
    """Reoptimize the HF reference and rediagonalize spin determinants at each geometry."""
    mol, reference, core, frozen = model(unrestricted)
    mf = reference(mol)[0]
    a = ions.solve(mf, 'ip', 3, core_orbitals=core, frozen=frozen, correlate_core=corr,
                   include_double_core=both, auxbasis=adc_df.RI if fit else None, gpu=gpu)
    state = (uadc_grad if unrestricted else radc_grad).kernel(a)
    direction = np.random.default_rng(229).normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)

    def energy(h):
        moved = mol.set_geom_(mol.atom_coords()+h*direction, unit='Bohr', inplace=False)
        m = reference(moved)[0]
        eri = adc_df.ao_fit(moved) if fit else moved.intor('int2e')
        exact = control.full(m, 'ip', frozen, eri, core=core, corr=corr, both=both)
        assert exact.energy[1]-exact.energy[0] > 1.e-5
        return np.array([m.e_tot+exact.mp2, exact.energy[0]])

    ref, root = rhf.central(energy, 2.e-4)
    calculated = np.array([np.sum(g*direction) for g in (state.reference_gradient, state.gradient)])
    expected = np.array([ref, ref+root])
    assert_allclose(calculated, expected, atol=2.e-7, rtol=0.)
    return dict(uhf=unrestricted, fit=fit, gpu=gpu, corr=corr, both=both,
                reference=abs(calculated[0]-ref), total=abs(calculated[1]-ref-root),
                ip=abs(calculated[1]-calculated[0]-root))


def published(directory, *, gpu=False):
    """Compare spatial and both spin-resolved K edges with published SR-ADC(2)."""
    for label, atom, table in uadc_cvs_x2c.CASES:
        elements = {site.split()[0] for site in atom.split(';')}
        basis = {s: uadc_cvs_x2c.read_cfour_x2c(directory, s) for s in elements}
        mol = gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0)
        mf = scf.RHF(mol).sfx2c1e().run(conv_tol=1.e-12)
        for ncvs, target in enumerate(table, 1):
            ref = radc_cvs.native_ip(mf, ncvs, nroots=1)
            r = ions.solve(mf, 'ip', ncvs=ncvs, gpu=gpu)
            u = ions.solve(mf.to_uhf(), 'ip', 2, ncvs=ncvs, gpu=gpu)
            assert len(r.E) == 1 and set(u.spin_channels) == {'alpha', 'beta'}
            assert len(u.E) == 2
            assert_allclose(r.E*HARTREE2EV, target, atol=.005, rtol=0.)
            assert_allclose(u.E*HARTREE2EV, target, atol=.005, rtol=0.)
            assert_allclose(u.E, r.E[0], atol=1.e-9, rtol=0.)
            assert_allclose(2*u.P, r.P[0], atol=1.e-8, rtol=0.)
            assert_allclose(r.E, ref.energy, atol=1.e-9, rtol=0.)
            assert_allclose(r.P, ref.strength, atol=1.e-8, rtol=0.)
            x = mf.mo_coeff @ ref.x.T
            residue = np.stack([x @ x.T]*2)
            errors = []
            for a in (r, u):
                errors.append(control._max(a.pole_groups[0].density()-residue))
            assert max(errors) < 5.e-8
            yield dict(name=label, ncvs=ncvs, gpu=gpu, target_ev=target,
                       computed_ev=r.E[0]*HARTREE2EV, strength=r.P[0],
                       error_ev=abs(r.E[0]*HARTREE2EV-target),
                       energy=control._max(u.E-ref.energy[0]),
                       pole=control._max(2*u.P-ref.strength[0]), residue=max(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cfour', type=Path)
    mode.add_argument('--prefix', action='store_true')
    mode.add_argument('--tiny', action='store_true')
    mode.add_argument('--derivatives', action='store_true')
    args = p.parse_args()
    if args.cfour:
        rows = published(args.cfour, gpu=args.gpu)
    elif args.prefix:
        rows = (prefix(case, gpu=args.gpu) for case in ('water', 'nh2', 'ch2', 'co'))
    else:
        run = tiny if args.tiny else derivative
        rows = (run(*flags, gpu=args.gpu) for flags in product((False, True), repeat=4))
    for result in rows:
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
