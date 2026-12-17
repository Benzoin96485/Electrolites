"""Compare analytic EOM-EE gradients to independent CPU energy derivatives.

Run python tests/test_eom_grad_gpu.py [RHF UHF ROHF crossing closed_shell optimize tiny scanner].
The default runs RHF, UHF, ROHF and crossing. optimize requires geomeTRIC.
Add --full to check all Cartesian components.
"""
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import df, gto, scf
from pyscf.cc import dfccsd, dfuccsd, eom_rccsd, eom_uccsd

from electrolites import eom_grad
from electrolites.eom_tracking import EETracker


def reference(mol, method, fit, field=0., dm0=None):
    mf = getattr(scf, method)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='weigend')
    if field:
        h = mf.get_hcore() + field*mol.intor_symmetric('int1e_r', comp=3)[2]
        mf.get_hcore = lambda *args, **kwargs: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel(dm0=dm0)
    if not mf.converged:
        opt = mf.newton()
        opt.conv_tol, opt.conv_tol_grad = 1e-12, 1e-10
        opt.kernel(mf.mo_coeff, mf.mo_occ)
        assert opt.converged
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = opt.mo_coeff, opt.mo_occ, opt.mo_energy
        mf.e_tot, mf.converged = opt.e_tot, True
    return mf


def cpu_energies(mf, frozen, index):
    """PySCF right actions only. No Lambda solution or response densities."""
    if mf.mol.spin:
        u = mf.to_uhf()
        u.get_hcore = mf.get_hcore
        mc = dfuccsd.UCCSD(u, frozen=frozen)
        solver = eom_uccsd.EOMEESpinKeep
    else:
        mc = dfccsd.RCCSD(mf, frozen=frozen)
        solver = eom_rccsd.EOMEESinglet
    mc.with_df = df.DF(mf.mol, auxbasis=df.make_auxbasis(mf.mol, mp2fit=True))
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 180
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    assert mc.converged
    obj = solver(mc)
    h = obj.make_imds(eris)
    # Diagonalize the full problem so an iterative guess cannot miss
    # an intervening root at just one of the displaced geometries.
    a = np.column_stack([obj.matvec(v, h) for v in np.eye(obj.vector_size())])
    w = np.linalg.eigvals(a)
    w = np.sort(w.real[abs(w.imag) < 1e-9])
    assert np.min(abs(np.delete(w, index)-w[index])) > 1e-4
    return np.array([mc.e_tot, mc.e_tot + w[index]])


def cpu_energy(mf, frozen, index):
    return cpu_energies(mf, frozen, index)[1]


def derivative(fn, h):
    return (8*(fn(h) - fn(-h)) - fn(2*h) + fn(-2*h))/(12*h)


def setup(method):
    spin = int(method != 'RHF')
    atom = ('N' if spin else 'O') + ' 0 0 0; H .03 .8 .62; H 0 -.82 .59'
    mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
    # Include both all-electron and frozen-core cases and a second root.
    return mol, method == 'ROHF', None if method == 'UHF' else 1, int(method == 'RHF')


def finite(method, axes):
    mol, fit, frozen, index = setup(method)
    geom = mol.atom_coords()
    dm0 = reference(mol, method, fit).make_rdm1()

    def energy(coords, field=0.):
        m = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return cpu_energy(reference(m, method, fit, field, dm0), frozen, index)

    g = []
    for axis in axes:
        direction = np.eye(geom.size)[axis].reshape(geom.shape)
        g.append(derivative(lambda h: energy(geom + h*direction), .002))
    moment = derivative(lambda h: energy(geom, h), .0002)
    return energy(geom), np.array(g), moment


def check(method, axes):
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    mol, fit, frozen, index = setup(method)
    mf = reference(mol, method, fit)
    mc = (DFUCCSD if mol.spin else DFCCSD)(mf, frozen=frozen)
    assert_raises(RuntimeError, eom_grad.kernel, mc)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 1e-11, 180
    mc.kernel()
    if method == 'ROHF':
        mc._lambda_direct = True
    # A cached ground-state or triples Lambda must survive the excited state.
    mc.l1, mc.l2, mc._lambda_kind = mc.t1, mc.t2, 'ccsd_t'
    x = mc.eomee_grad(index)
    assert abs(x.density_error) < 1e-8
    tracked = eom_grad.kernel(mc, nroots=index+2, tracker=EETracker(index))
    assert x.index == tracked.index == index and tracked.selection.accepted
    assert x.selection is None
    assert_allclose(tracked.gradient, x.gradient, atol=1e-9, rtol=0)
    assert mc.l1 is mc.t1 and mc.l2 is mc.t2 and mc._lambda_kind == 'ccsd_t'
    assert_allclose(x.gradient.sum(0), 0., atol=1e-9)
    assert_allclose(np.cross(mol.atom_coords(), x.gradient).sum(0), 0., atol=1e-8)
    d = np.asarray(x.dm1)
    assert_allclose(d, d.swapaxes(-1, -2), atol=1e-11)
    assert_allclose(d.trace(axis1=-1, axis2=-2), mol.nelec if mol.spin else mol.nelectron,
                    atol=1e-10, rtol=0)
    c = np.asarray(mc.mo_coeff)
    dm = c @ d @ c.swapaxes(-1, -2)
    if mol.spin:
        dm = dm.sum(axis=0)
    moment = np.vdot(dm, mol.intor_symmetric('int1e_r', comp=3)[2])
    energy, g, f = finite(method, axes)
    err = max(abs(x.gradient.ravel()[axes]-g))
    print(method, 'root', index+1, 'components', len(axes), 'energy', abs(energy-x.energy),
          'gradient', err, 'density', abs(moment-f), 'reconstruction', x.density_error, flush=True)
    assert_allclose(x.energy, energy, rtol=0, atol=1e-9)
    assert_allclose(x.gradient.ravel()[axes], g, rtol=0, atol=1e-7)
    assert_allclose(moment, f, rtol=0, atol=2e-7)


def crossing():
    from test_eom_tracking_gpu import calculate
    a, _ = calculate(104)
    b, _ = calculate(108)
    tracker = EETracker(3)
    x = eom_grad.kernel(a, nroots=5, tracker=tracker)
    assert x.index == 3
    assert_raises(RuntimeError, eom_grad.kernel, b, nroots=4, tracker=tracker)
    y = eom_grad.kernel(b, nroots=5, tracker=tracker)
    assert y.index == 4 and y.selection.scores[4] > .99
    ref = eom_grad.kernel(b, 4, nroots=5)
    assert_allclose(ref.gradient, y.gradient, rtol=0, atol=1e-9)
    z = eom_grad.kernel(a, nroots=5, tracker=tracker)
    assert z.index == 3
    assert_allclose(z.gradient, x.gradient, rtol=0, atol=1e-9)
    print('NH2 crossing', x.index, y.index, z.index, y.selection.scores[4])


def tiny():
    from electrolites.dfccsd import DFCCSD

    mol = gto.M(atom='H 0 0 0; H 0 0 .75', basis='sto-3g', verbose=0)
    mf = reference(mol, 'RHF', False)
    mc = DFCCSD(mf)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    # Only two independent singlet amplitudes, fewer than the usual
    # number of extra Davidson guesses for the left eigenvectors.
    one = mc.eomee_grad(nroots=1)
    two = mc.eomee_grad(nroots=2, tracker=EETracker())
    assert_allclose(one.gradient, two.gradient, atol=1e-9, rtol=0)

    def energy(h):
        coords = mol.atom_coords()
        coords[1, 2] += h
        m = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return cpu_energy(reference(m, 'RHF', False), None, 0)

    ref = derivative(energy, .002)
    assert_allclose(one.gradient[1, 2], ref, atol=1e-7, rtol=0)
    print('H2 gradient difference', abs(one.gradient[1, 2]-ref))


def scanner_backends():
    for method in ('RHF', 'UHF', 'ROHF'):
        mol, _, _, _ = setup(method)
        coords = mol.atom_coords(unit='Angstrom')
        coords[0, 2] += .02
        results = []
        for gpu in (True, False):
            mf = getattr(scf, method)(mol).density_fit(auxbasis='weigend')
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
            if gpu:
                mf = mf.to_gpu()
            original, original_fit = mf.mol, mf.with_df.mol
            scan = eom_grad.Scanner(mf, nroots=3, frozen=1)
            points = []
            for geom in (mol, coords):
                e, g = scan(geom)
                assert scan.converged and scan.result.selection.accepted
                points.append(np.r_[e, g.ravel()])
            assert mf.mo_coeff is None and mf.mol is original and mf.with_df.mol is original_fit
            results.append(np.array(points))
        err = abs(results[0] - results[1])
        print(method, 'maxdiff', err[:, 0].max(), err[:, 1:].max())
        assert err[:, 0].max() < 1e-8 and err[:, 1:].max() < 1e-7


def closed_shell():
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H .015 -.757 .587',
                basis='cc-pvdz', verbose=0)
    rhf = scf.RHF(mol).run(conv_tol=1e-12)
    r, u = DFCCSD(rhf), DFUCCSD(rhf.to_uhf())
    for mc in (r, u):
        mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
        mc.kernel()
    p = u.eomee_properties(3, with_density=True)
    for k in ('dm_0k', 'dm_k0'):
        a, b = p[k]
        # The first two UHF states have opposite and equal spin blocks,
        # respectively, in the same orbital representation.
        assert np.linalg.norm(a[0]) > .1
        assert_allclose(a[0], -b[0], rtol=0, atol=1e-8)
        assert_allclose(a[1], b[1], rtol=0, atol=1e-8)
    triplet = u.eomee_grad(0, nroots=3)
    singlet = u.eomee_grad(1, nroots=3)
    ref = r.eomee_grad(0, nroots=3)
    assert_allclose(singlet.energy, ref.energy, rtol=0, atol=1e-9)
    assert_allclose(singlet.gradient, ref.gradient, rtol=0, atol=1e-8)
    assert_allclose(sum(singlet.dm1), ref.dm1, rtol=0, atol=1e-8)
    assert_allclose(triplet.excitation, p['e'][0], rtol=0, atol=1e-9)
    assert np.max(abs(triplet.gradient - singlet.gradient)) > .001
    print('UHF spin parity - +', 'triplet', triplet.excitation, 'singlet', singlet.excitation,
          'RHF gradient difference', np.max(abs(singlet.gradient - ref.gradient)))


def optimize():
    from pyscf.geomopt import geometric_solver

    theta = np.deg2rad(114 / 2)
    y, z = 1.03*np.sin(theta), 1.03*np.cos(theta)
    mol = gto.M(atom=[('N', (0, 0, 0)), ('H', (0, y, z)), ('H', (0, -y, z))],
                basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-9, 200
    scanner = eom_grad.Scanner(mf, nroots=3)
    history = []

    def record(env):
        r = scanner.result
        assert scanner.converged and r.selection.accepted and r.index == 0
        history.append(r.energy)
        print('step', len(history), r.energy, abs(r.gradient).max(), r.selection.scores)

    ok, final = geometric_solver.kernel(scanner, maxsteps=17, callback=record)
    assert ok and scanner.e_tot < history[0] - .005
    assert np.max(abs(scanner.result.gradient)) < 1e-4
    assert mf.mo_coeff is None
    assert_allclose(final.atom_coords(), scanner.mol.atom_coords(), atol=1e-8)
    saved = scanner.result
    invalid = gto.M(atom='O 0 0 0; H 0 0 1; H 0 1 0', basis='sto-3g', verbose=0)
    assert_raises(ValueError, scanner, invalid)
    assert not scanner.converged and scanner.result is saved
    print('optimized', final.atom_coords(unit='Angstrom'))


if __name__ == '__main__':
    cases = [a for a in sys.argv[1:] if a != '--full']
    for case in cases or ['RHF', 'UHF', 'ROHF', 'crossing']:
        if case == 'crossing':
            crossing()
        elif case == 'closed_shell':
            closed_shell()
        elif case == 'optimize':
            optimize()
        elif case == 'tiny':
            tiny()
        elif case == 'scanner':
            scanner_backends()
        else:
            check(case, list(range(9)) if '--full' in sys.argv else [2, 4])
    print('all passed')
