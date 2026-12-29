"""Larger SF gradient controls at published geometries. See M3_UEOM_SF_GRAD."""
import argparse
import itertools
import json
import time

import numpy as np
from numpy.testing import assert_allclose
from pyscf import df, gto, scf, symm
from pyscf.data.nist import HARTREE2EV


# Fig. 1, first numbers for the rectangular and square ground states.
# Long C-C, short C-C, C-H (angstrom) and H-C-C along the long bond (degrees).
RECTANGLE = np.array([1.551, 1.344, 1.081, 134.9])
SQUARE = np.array([1.440, 1.440, 1.080, 135.])
HALF_UNIT = np.array([.0005, .0005, .0005, .05])


def ring(geometry):
    long, short, ch, angle = geometry
    theta = np.deg2rad(180-angle)
    x, y = long/2, short/2
    atoms = []
    for atom, a, b in (('C', x, y), ('H', x+ch*np.cos(theta), y+ch*np.sin(theta))):
        for i, j in itertools.product([-1, 1], repeat=2):
            atoms.append((atom, (i*a, j*b, 0.)))
    return gto.M(atom=atoms, spin=2, basis={'C': 'cc-pvtz', 'H': 'cc-pvdz'}, verbose=0)


def hf(mol):
    mf = scf.UHF(mol)
    mf.chkfile = None
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 180, 1e-12, 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('reference UHF did not converge')
    return mf


def _ladder(mf, right):
    na, nb = mf.mol.nelec
    overlaps = mf.mo_coeff[0][:, :na].T @ mf.get_ovlp() @ mf.mo_coeff[1][:, nb:]
    proj = np.asarray(right)[:, :overlaps.size] @ overlaps.ravel()
    return abs(proj) / np.linalg.norm(overlaps)


def _device(mf, auxbasis):
    from electrolites.dfuccsd import DFUCCSD
    start = time.monotonic()
    mc = DFUCCSD(mf, auxbasis=auxbasis)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    print('auxbasis', mc.auxmol.nao, auxbasis, flush=True)
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('device DF-UCCSD did not converge')
    print('ccsd', mc.e_tot, 'seconds', time.monotonic()-start, flush=True)
    return mc


def _report(result):
    g = result.gradient
    return dict(index=result.index, energy=result.energy, omega=result.excitation,
                gap=result.gap, gradient=g.tolist(), reconstruction=result.density_error,
                translation=np.max(abs(g.sum(axis=0))), max_gradient=np.max(abs(g)),
                right=result.right_residual, left=result.left_residual)


def _rectangle_symmetry(mf, pairs):
    """Use molecular symmetries to check the leading flip and target irrep."""
    mol = mf.mol.copy().build(False, False, symmetry='D2h')
    na, nb = mol.nelec
    ir = [symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo[:, :n])
          for mo, n in zip(mf.mo_coeff, (na, nb+1))]
    ref = np.bitwise_xor.reduce(np.r_[ir[0], ir[1][:nb]])
    # For a rectangular closed-shell component, an electron leaves the
    # higher singly occupied orbital and pairs with the lower one.
    r1 = pairs.right[0, :na*(mol.nao-nb)].reshape(na, -1)
    i, a = np.unravel_index(abs(r1).argmax(), r1.shape)
    print('dominant lowering single', i, a+nb, abs(r1[i, a]), flush=True)
    if (i, a) != (na-1, 0) or abs(r1[i, a]) < .7:
        raise RuntimeError('unexpected leading flip for the rectangular target')
    target = ref ^ ir[0][i] ^ ir[1][nb+a]
    irreps = [symm.irrep_id2name('D2h', x) for x in (ref, ir[0][i], ir[1][nb+a], target)]
    if irreps[-1] != 'Ag':
        raise RuntimeError(f'unexpected rectangular target symmetry {irreps}')
    return irreps


def _square_symmetry(mf, pairs):
    """Check the relative character of the spin flip in the carbon pz basis.

    The square triplet reference has A2g symmetry. A B1g target requires
    the B2g flip, with characters -1, -1, +1 under C4z, C2x and inversion.
    These checks are invariant to rotations within the two degenerate
    frontier pairs. All pz factors acquire the same sign, twice.
    """
    na, nb = mf.mol.nelec
    ca, cb = mf.mo_coeff
    r1 = pairs.right[0, :na*(mf.mol.nao-nb)].reshape(na, -1)
    labels = mf.mol.ao_labels(fmt=False)
    pz = [i for i, (_, atom, shell, m) in enumerate(labels)
          if atom == 'C' and shell.endswith('p') and m == 'z']
    block = ca[pz, :na] @ r1 @ cb[pz, nb:].T
    blocks = np.arange(len(pz)).reshape(4, -1)
    chars = []
    for perm in ([2, 0, 3, 1], [1, 0, 3, 2], [3, 2, 1, 0]):
        idx = blocks[perm].ravel()
        chars.append(float(np.vdot(block, block[np.ix_(idx, idx)])/np.vdot(block, block)))
    weight = np.linalg.norm(r1[-2:, :2])
    print('square flip characters', chars, 'frontier norm', weight, flush=True)
    assert_allclose(chars, [-1., -1., 1.], atol=1e-6, rtol=0)
    if weight < .7:
        raise RuntimeError('weak frontier component for square cyclobutadiene')
    return ['A2g', 'B2g', 'B1g']


def cyclobutadiene(larger, geometry=RECTANGLE):
    """Ground-state component at a D2h or D4h geometry with all orbitals active."""
    import gc
    import cupy as cp
    from electrolites import ueom_sf_grad

    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    start = time.monotonic()
    square = np.array_equal(geometry, SQUARE)
    mol = ring(geometry)
    aux = {'C': 'cc-pvqz-ri', 'H': 'cc-pvtz-ri'} if larger else df.make_auxbasis(
        mol, mp2fit=True)
    mf = hf(mol)
    s2 = mf.spin_square()[0]
    print('UHF', mf.e_tot, 'S2', s2, 'nao', mol.nao, 'seconds', time.monotonic()-start,
          flush=True)
    mc = _device(mf, aux)
    assert tuple(mc.nocc) == (15, 13) and tuple(mc.nmo) == (140, 140)
    pairs = mc.eomsf_pairs(2, delta_ms=-1)
    proj = _ladder(mf, pairs.right)
    print('pairs', pairs.energies, 'ladder', proj, 'seconds', time.monotonic()-start,
          flush=True)
    irreps = _square_symmetry(mf, pairs) if square else _rectangle_symmetry(mf, pairs)
    if not (proj[0] < .2 and proj[1] > .8 and pairs.energies[0] < 0):
        raise RuntimeError('ambiguous ground-state and triplet partner assignment')
    result = ueom_sf_grad.from_pairs(mc, pairs, 0)
    report = dict(case='C4H4', larger=larger, geometry=geometry.tolist(),
                  naux=mc.auxmol.nao, ladder=proj.tolist(),
                  irreps=irreps, spin_square=s2, seconds=time.monotonic()-start,
                  **_report(result))
    print(json.dumps(report), flush=True)
    assert_allclose(result.gradient[:, 2], 0., atol=2e-8)
    assert report['translation'] < 1e-7
    return report



def barrier(larger):
    """Electronic automerization barrier from the published rounded structures."""
    from pyscf.data.nist import AVOGADRO, HARTREE2J

    minimum = cyclobutadiene(larger, RECTANGLE)
    saddle = cyclobutadiene(larger, SQUARE)
    value = (saddle['energy']-minimum['energy'])*HARTREE2J*AVOGADRO/4184
    print(json.dumps(dict(case='barrier', larger=larger,
                          kcal_mol=value, difference_kcal_mol=value-7.6)), flush=True)


def rounding(larger):
    """Measure the local displacement needed to cancel four residual forces."""
    from scipy.optimize import lsq_linear

    def evaluate(shift):
        report = cyclobutadiene(larger, RECTANGLE + shift*HALF_UNIT)
        g = np.array(report['gradient'])
        # Symmetry relates all four C atoms and all four H atoms.
        signs = np.sign(ring(RECTANGLE).atom_coords()[:, :2])
        unique = g[[0, 4], :2]
        assert_allclose(g[:, :2], -signs*np.repeat(unique, 4, axis=0), atol=1e-7, rtol=0)
        return unique.ravel()

    origin = evaluate(np.zeros(4))
    slopes = np.column_stack([evaluate(d)-origin for d in np.eye(4)])
    delta = np.linalg.solve(slopes, -origin)
    trial = evaluate(delta)
    data = dict(case='rounding', larger=larger, step_half_units=delta.tolist(),
                geometry=(RECTANGLE + delta*HALF_UNIT).tolist(),
                projected_max_gradient=np.max(abs(trial)), condition=np.linalg.cond(slopes))
    if np.max(abs(delta)) <= 1.:
        # Reuse the same local slopes for a second correction, evaluating
        # the analytic gradient again at the resulting geometry.
        refined = delta - np.linalg.solve(slopes, trial)
        data.update(refined_step=refined.tolist(),
                    refined_geometry=(RECTANGLE + refined*HALF_UNIT).tolist(),
                    refined_max_gradient=np.max(abs(evaluate(refined))))
    else:
        fit = lsq_linear(slopes, -origin, bounds=(-1., 1.), tol=1e-15)
        if not fit.success:
            raise RuntimeError('bounded linearized correction failed')
        data.update(bounded_step=fit.x.tolist(),
                    bounded_max_gradient=np.max(abs(evaluate(fit.x))))
    print(json.dumps(data), flush=True)


def methylene(geometry='X'):
    """CH2 at one of the geometries of Nanda and Krylov (2016), Table VII."""
    from benchmarks.ueom_sf_left import CH2

    r, angle, _ = CH2[geometry]
    x, z = r*np.sin(np.deg2rad(angle/2)), -r*np.cos(np.deg2rad(angle/2))
    atom = [('C', (0., 0., 0.)), ('H', (x, 0., z)), ('H', (-x, 0., z))]
    return gto.M(atom=atom, spin=2, basis='cc-pvtz', verbose=0)


def _direction():
    d = np.array([[0., 0., -2.], [.5, 0., 1.], [-.5, 0., 1.]])
    return d/np.linalg.norm(d)


def _ch2_sample(displacement, field):
    """Independent host DF-UCCSD, then PySCF's right spin-flip action."""
    from pyscf import lib
    from pyscf.cc import dfuccsd, eom_uccsd
    from benchmarks.ueom_sf_grad import _AmplitudeDIIS, _OrbitalDIIS

    mol = methylene()
    mol.set_geom_(mol.atom_coords()+displacement*_direction(), unit='Bohr')
    aux = df.make_auxbasis(mol, mp2fit=True)
    mf = scf.UHF(mol)
    h = mf.get_hcore() + field*mol.intor_symmetric('int1e_r', comp=3)[2]
    mf.get_hcore = lambda *args, **kwargs: h
    mf.DIIS = _OrbitalDIIS
    mf.chkfile = None
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 180, 1e-13, 2e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('host CH2 HF did not converge')
    cc = dfuccsd.UCCSD(mf)
    cc.with_df = df.DF(mol, auxbasis=aux)
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-13, 5e-11, 180
    cc.diis = _AmplitudeDIIS(cc, incore=True)
    eris = cc.ao2mo()
    cc.kernel(eris=eris)
    if not cc.converged:
        raise RuntimeError('host CH2 CC did not converge')
    eom = eom_uccsd.EOMEESpinFlip(cc)
    imds = eom.make_imds(eris)
    action, diag = eom.gen_matvec(imds=imds)
    guesses = eom.get_init_guess(nroots=3, koopmans=True, diag=diag)
    converged, values, vectors = lib.davidson_nosym1(
        action, guesses, diag, tol=1e-12, tol_residual=1e-9, lindep=1e-22,
        max_cycle=100, max_space=32, nroots=3, verbose=0)
    if not np.all(converged) or np.max(abs(values.imag)) > 1e-10:
        raise RuntimeError('host CH2 spin-flip roots did not converge')
    residuals = [np.linalg.norm(eom.matvec(v, imds)-w*v) for w, v in zip(values, vectors)]
    proj = _ladder(mf, vectors)
    if not (max(residuals) < 2e-9 and proj[0] > .8 and max(proj[1:]) < .2
            and .03 < values[1]-values[0] < .04):
        raise RuntimeError(f'host CH2 root assignment failed: {values}, {residuals}, {proj}')
    return dict(displacement=displacement, field=field, energy=cc.e_tot+values[1].real,
                residual=max(residuals), ladder=proj.tolist(), roots=values.real.tolist())


def methylene_cpu(workers):
    from multiprocessing import get_context
    from benchmarks.ueom_sf_grad import STEPS

    steps = [.001, .0002]
    tasks = [(0., 0.)]
    tasks += [(k*steps[0], 0.) for k in STEPS]
    tasks += [(0., k*steps[1]) for k in STEPS]
    with get_context('spawn').Pool(workers) as pool:
        samples = pool.starmap(_ch2_sample, tasks)
    return dict(steps=steps, samples=samples)


def methylene_gpu(data):
    from electrolites import ueom_sf_grad
    from benchmarks.ueom_sf_grad import derivative

    mol = methylene()
    mf = hf(mol)
    mc = _device(mf, df.make_auxbasis(mol, mp2fit=True))
    p = mc.eomsf_pairs(3, delta_ms=-1)
    proj = _ladder(mf, p.right)
    if not (proj[0] > .8 and max(proj[1:]) < .2):
        raise RuntimeError('ambiguous triplet partner in CH2')
    result = ueom_sf_grad.from_pairs(mc, p, 1)
    c = np.asarray(mc.mo_coeff)
    d = (c @ np.asarray(result.dm1) @ c.swapaxes(-2, -1)).sum(axis=0)
    moment = np.sum(d * mol.intor_symmetric('int1e_r', comp=3)[2])
    g = np.sum(result.gradient * _direction())
    energies = [x['energy'] for x in data['samples']]
    derivatives = [derivative(np.array(row).reshape(1, 4, 1), step)[0, 0]
                   for row, step in zip((energies[1:5], energies[5:]), data['steps'])]
    error = abs(np.asarray(derivatives)-[g, moment])
    report = dict(case='CH2', naux=mc.auxmol.nao, ladder=proj.tolist(),
                  gradient_direction=g, field_z=moment, roots=p.energies.tolist(),
                  dipole_z=mol.atom_charges() @ mol.atom_coords()[:, 2]-moment,
                  gap_eV=(p.energies[1]-p.energies[0])*HARTREE2EV,
                  gradient_error=error[0], field_error=error[1],
                  energy_error=abs(result.energy-energies[0]), **_report(result))
    print(json.dumps(report), flush=True)
    assert_allclose(result.energy, energies[0], atol=2e-9, rtol=0)
    assert_allclose([g, moment], derivatives, atol=2e-7, rtol=0)


def dipoles():
    """Table VII, including the orbital relaxation specified in footnote a."""
    from electrolites import ueom_sf_grad

    # Low-spin triplet partner first, then three other roots in order
    # of increasing energy. Both middle states at c have the same entry.
    published = {'X': [-.2, -.6, -.3, -.1], 'b': [-.2, -.5, -.3, -.1],
                 'a': [-.3, -.7, -.4, -.2], 'c': [-.1, -.1, -.1, -.1]}
    for geometry, reference in published.items():
        mol = methylene(geometry)
        mf = hf(mol)
        mc = _device(mf, df.make_auxbasis(mol, mp2fit=True))
        p = mc.eomsf_pairs(4, delta_ms=-1)
        proj = _ladder(mf, p.right)
        triplet = int(proj.argmax())
        if not (len(proj) == 4 and proj[triplet] > .8 and np.max(np.delete(proj, triplet)) < .2):
            raise RuntimeError(f'ambiguous low-spin triplet at {geometry}')
        order = [triplet] + [i for i in range(4) if i != triplet]
        position = mol.intor_symmetric('int1e_r', comp=3)[2]
        nuclear = mol.atom_charges() @ mol.atom_coords()[:, 2]
        c = np.asarray(mc.mo_coeff)
        mu = []
        for index in order:
            result = ueom_sf_grad.from_pairs(mc, p, index, density_only=True)
            d = c @ np.asarray(result.dm1) @ c.swapaxes(-2, -1)
            mu.append(nuclear - np.sum(d*position))
        difference = np.array(mu)-reference
        print(json.dumps(dict(case='dipoles', geometry=geometry, order=order,
                              ladder=proj.tolist(), dipole_z=mu,
                              difference=difference.tolist())), flush=True)


if __name__ == '__main__':
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument('--cyclobutadiene', choices=['default', 'larger'])
    run.add_argument('--barrier', choices=['default', 'larger'])
    run.add_argument('--rounding', choices=['default', 'larger'])
    run.add_argument('--dipoles', action='store_true')
    run.add_argument('--ch2-cpu', type=Path)
    run.add_argument('--ch2-gpu', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.cyclobutadiene:
        cyclobutadiene(args.cyclobutadiene == 'larger')
    elif args.barrier:
        barrier(args.barrier == 'larger')
    elif args.rounding:
        rounding(args.rounding == 'larger')
    elif args.dipoles:
        dipoles()
    elif args.ch2_cpu:
        args.ch2_cpu.write_text(json.dumps(methylene_cpu(args.workers), indent=2)+'\n')
    else:
        methylene_gpu(json.loads(args.ch2_gpu.read_text()))
