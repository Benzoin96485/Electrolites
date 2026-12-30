"""Reproduce isolated SF gradients against independent PySCF energy stencils.

Use --cpu FILE to record fitted PySCF total energies, then --gpu FILE
to compare electronic moments and nuclear gradients with those controls.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from pyscf import df, gto, lib, scf
from pyscf.cc import dfuccsd, eom_uccsd


NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
H2 = 'H 0 0 0; H .2 .1 .9'
# Atom, spin, SCF reference, fit SCF, frozen orbitals, roots (delta_ms, index)
CASES = {
    'uhf': (NH2, 1, 'UHF', False, None, ((-1, 1), (1, 0))),
    'rohf': (NH2, 1, 'ROHF', True, 1, ((-1, 1), (1, 0))),
    'frozen': (NH2, 1, 'UHF', True, ([1], [0]), ((-1, 0), (1, 1))),
    'unequal': (NH2, 1, 'UHF', False, ([1], []), ((-1, 1), (1, 0))),
    'h2': (H2, 0, 'UHF', False, None, ((-1, 0), (1, 0))),
}
STEPS = (-2, -1, 1, 2)


class _AmplitudeDIIS(lib.diis.DIIS):
    """Uniform scaling avoids an absolute DIIS rank cutoff in tight solves."""

    def update(self, x, xerr=None):
        if xerr is not None:
            xerr = 1.e5*xerr
        return super().update(1.e5*x, xerr)*1.e-5


class _OrbitalDIIS(scf.diis.CDIIS):
    def push_err_vec(self, xerr):
        super().push_err_vec(1.e5*xerr)


def molecule(case):
    atom, spin = CASES[case][:2]
    return gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)


def reference(case, mol, potential=None, initial=None):
    method, fit = CASES[case][2:4]
    return hf_reference(mol, method, fit, potential, initial)


def hf_reference(mol, method, fit, potential=None, initial=None):
    """Tight canonical reference for the independent SF energy controls."""
    mf = getattr(scf, method)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='weigend')
    if potential is not None:
        h0 = mf.get_hcore()
        mf.get_hcore = lambda *args, **kwargs: h0 + potential
        if method == 'ROHF' and potential.ndim == 3:
            # ROHF.get_fock expects a common hcore. Give it exactly the
            # same alpha/beta Fock matrices by moving the two shifts to
            # the matching potential blocks. Keep the full one-electron
            # perturbation in energy_elec and in the subsequent UCCSD.
            native = mf.get_fock

            def spin_fock(h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
                if vhf is None:
                    vhf = mf.get_veff(mol, dm)
                return native(h0, s1e, vhf+potential, dm, *args, **kwargs)

            mf.get_fock = spin_fock
    mf.chkfile = None
    mf.DIIS = _OrbitalDIIS
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 200
    mf.kernel(dm0=initial)
    if method == 'ROHF' and potential is not None and potential.ndim == 3:
        del mf.get_fock
    del mf.DIIS  # Keep the host-only DIIS class out of PySCF to_gpu().
    if not mf.converged:
        raise RuntimeError('reference HF did not converge')
    return mf


def sector_matrices(mc, eris):
    """Determine spin labels from PySCF's unpacking, then build each column."""
    solver = eom_uccsd.EOMEESpinFlip(mc)
    imds = solver.make_imds(eris)
    n = solver.vector_size()
    (ab, _), (_, aaba, abbb, _) = solver.vector_to_amplitudes(np.arange(1, n+1))
    direction = np.ones(n, dtype=int)
    for a in (ab, aaba, abbb):
        direction[a[a > 0]-1] = -1
    jacobian = np.column_stack([solver.matvec(v, imds) for v in np.eye(n)])
    assert_allclose(jacobian[direction[:, None] != direction], 0., atol=1.e-12)
    for s in (-1, 1):
        k = np.flatnonzero(direction == s)
        yield s, k, jacobian[np.ix_(k, k)]


def energies(case, mol, initial, potential=None):
    """No left amplitudes, density code or response equations enter here."""
    mf = reference(case, mol, potential, initial)
    u = mf.to_uhf()
    u.get_hcore = mf.get_hcore
    frozen, roots = CASES[case][4:]
    mc = dfuccsd.UCCSD(u, frozen=frozen)
    mc.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 2e-11, 180
    # H2 has just one independent doubles component. Avoid singular DIIS.
    mc.diis = False if case == 'h2' else _AmplitudeDIIS(mc, incore=True)
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    if not mc.converged:
        raise RuntimeError('PySCF UCCSD did not converge')
    spectrum = {}
    for s, _, matrix in sector_matrices(mc, eris):
        w = np.linalg.eigvals(matrix)
        spectrum[s] = w[np.argsort(w.real)]
    out = []
    for sector, i in roots:
        w = spectrum[sector]
        if abs(w[i].imag) > 1e-9 or np.min(abs(np.delete(w, i)-w[i]), initial=np.inf) < 1e-4:
            raise RuntimeError('reference state is complex or not isolated')
        out.append(float(mc.e_tot+w[i].real))
    return np.asarray(out)


def fields(mol):
    """Three position operators and individual alpha/beta AO probes."""
    probes = list(mol.intor_symmetric('int1e_r', comp=3))
    raw = np.random.default_rng(125).normal(size=(mol.nao, mol.nao))
    a = (raw + raw.T)/(2*mol.nao)
    b = np.zeros_like(a)
    probes.extend((np.stack((a, b)), np.stack((b, a))))
    return probes


def _sample(case, coords, potential, initial):
    mol = molecule(case)
    mol.set_geom_(coords, unit='Bohr')
    return energies(case, mol, initial, potential)


def cpu(case, axes=None, pool=None):
    mol = molecule(case)
    coords = mol.atom_coords()
    initial = reference(case, mol).make_rdm1()
    if axes is None:
        axes = list(range(coords.size))
    steps = [.0005, .0002]
    tasks = []
    for axis in axes:
        d = np.eye(coords.size)[axis].reshape(coords.shape)
        tasks.extend((case, coords+k*steps[0]*d, None, initial) for k in STEPS)
    for op in fields(mol):
        tasks.extend((case, coords, k*steps[1]*op, initial) for k in STEPS)
    if pool is None:
        samples = [_sample(*args) for args in tasks]
    else:
        samples = pool.starmap(_sample, tasks)
    result = np.asarray(samples).reshape(-1, len(STEPS), len(CASES[case][5]))
    return dict(case=case, axes=axes, steps=steps, energy=energies(case, mol, initial).tolist(),
                displacements=result[:len(axes)].tolist(), fields=result[len(axes):].tolist())


def derivative(samples, step):
    return np.einsum('k,ikj->ji', [1., -8., 8., -1.], samples)/(12*step)


def build_cc(case):
    from electrolites.dfuccsd import DFUCCSD

    mf = reference(case, molecule(case))
    mc = DFUCCSD(mf, frozen=CASES[case][4])
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 1e-11, 180
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('device DFUCCSD did not converge')
    return mc


def gpu(control):
    from electrolites import ueom_sf_grad

    case = control['case']
    mc = build_cc(case)
    hg, hf = control['steps']
    gs = derivative(control['displacements'], hg)
    moments = derivative(control['fields'], hf)
    roots = CASES[case][5]
    for k, (delta, i) in enumerate(roots):
        result = ueom_sf_grad.kernel(mc, i, delta_ms=delta)
        c, d = np.asarray(mc.mo_coeff), np.asarray(result.dm1)
        da = c @ d @ c.swapaxes(-1, -2)
        f = np.array([np.sum(da*op) for op in fields(mc.mol)])
        g = result.gradient
        selected = g.ravel()[control['axes']]
        err = dict(case=case, delta_ms=delta, index=i, energy=result.energy,
                   energy_error=abs(result.energy-control['energy'][k]),
                   gradient_error=np.max(abs(selected-gs[k])),
                   density_error=np.max(abs(f-moments[k])),
                   reconstruction=result.density_error,
                   translation=np.max(abs(g.sum(axis=0))),
                   torque=np.max(abs(np.cross(mc.mol.atom_coords(), g).sum(axis=0))),
                   fields=f.tolist(), gradient=g.tolist(),
                   left=result.left_residual, right=result.right_residual)
        print(json.dumps(err), flush=True)
        assert_allclose(result.energy, control['energy'][k], atol=2e-9, rtol=0)
        assert_allclose(selected, gs[k], atol=1e-7, rtol=0)
        assert_allclose(f, moments[k], atol=2e-7, rtol=0)
        assert_allclose(d, d.swapaxes(-1, -2), atol=1e-11, rtol=0)
        assert abs(result.density_error) < 2e-8
        assert err['translation'] < 1e-9 and err['torque'] < 1e-8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument('--cpu', type=Path)
    paths.add_argument('--gpu', type=Path)
    parser.add_argument('--cases', nargs='+', choices=tuple(CASES), default=tuple(CASES))
    parser.add_argument('--workers', type=int, default=1, help='CPU energy workers')
    args = parser.parse_args()
    if args.cpu:
        from multiprocessing import get_context
        records = {}
        with get_context('spawn').Pool(args.workers) as pool:
            for case in args.cases:
                records[case] = cpu(case, pool=pool)
                print(case, records[case]['energy'], flush=True)
                args.cpu.write_text(json.dumps(records, indent=2)+'\n')
    else:
        records = json.loads(args.gpu.read_text())
        for case in args.cases:
            gpu(records[case])
