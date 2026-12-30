"""Projected-TDA magnetism versus full determinant operators and finite fields.

python -m benchmarks.soc_magnetism
python -m benchmarks.soc_magnetism --timing
python -m benchmarks.soc_magnetism --water cpu
"""
from math import sqrt

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from scipy.linalg import block_diag, expm, expm_frechet

from benchmarks.soc_multiplets import Determinants
from benchmarks.soc_projection import CH2, _project, _somf
from electrolites import soc_response, somf
from electrolites._population import host

WATER = 'O 0 0 0; H 0 .759 .586; H 0 -.759 .586'
CHOICE = dict(states=[1, 2], lower=[2, 3], higher=1)
RADICAL = dict(states=[1, 2, 5], higher=[1, 2])
MU = nist.BOHR_MAGNETON/nist.HARTREE2J
SCALE = .1*nist.AVOGADRO*nist.BOHR_MAGNETON


def reference(radical=False, basis='sto-3g'):
    mol = gto.M(atom=WATER if radical else CH2, spin=1 if radical else 2, charge=int(radical),
                basis=basis, verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)


def direct(space, out, origin):
    """Build all spin and orbital matrices independently across every M."""
    mol = space._mol
    ca, cb = map(host, space._coeff)
    c = block_diag(ca, cb)
    det = Determinants(mol.nelec, mol.nao)
    overlap = mol.intor_symmetric('int1e_ovlp')
    minus = det.one(c.T @ np.kron([[0., 0.], [1., 0.]], overlap) @ c)
    raw = _project(det, space, out, minus)
    states = []
    for (change, _), v in zip(out.roots, (raw @ out.transform).T):
        states.append(v)
        spin = .5*mol.spin+change
        for j in range(int(2*spin)):
            v = minus @ v/sqrt((j+1)*(2*spin-j))
            states.append(v)
    w = np.stack(states, axis=1)

    def apply(op):
        return w.T @ (det.one(c.T @ op @ c) @ w)

    dm = sum(a[:, :o] @ a[:, :o].T for a, o in zip((ca, cb), mol.nelec))
    z = _somf(mol, dm, out.metadata['method'])
    pauli = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])
    soc = apply(.5j*sum(np.kron(p, axis) for p, axis in zip(pauli, z)))
    spin = np.stack([apply(.5*np.kron(p, overlap)) for p in pauli])
    with mol.with_common_orig(origin):
        ao = mol.intor('int1e_cg_irxp', comp=3)
    orbital = np.stack([apply(-1j*np.kron(np.eye(2), m)) for m in ao])
    momentum = np.stack([apply(1j*np.kron(np.eye(2), m)) for m in mol.intor('int1e_ipovlp', comp=3)])
    return np.diag(out.spin_free)+soc, spin, orbital, momentum


def response(h, z, t, field):
    """Independent matrix-exponential response without divided differences."""
    kt = nist.BOLTZMANN*t/nist.HARTREE2J
    e0 = np.linalg.eigvalsh(h)[0]
    hb = h+MU*np.einsum('i,ijk->jk', field, z)
    e = np.linalg.eigvalsh(hb)
    scaled = -(hb-e[0]*np.eye(len(e)))/kt
    rho = expm(scaled)
    partition = rho.trace().real
    rho /= partition
    moment = -np.einsum('ij,aji->a', rho, z).real
    chi = []
    for op in z:
        deriv = expm_frechet(scaled, -MU/kt*op, compute_expm=False)
        deriv = (deriv-rho*deriv.trace())/partition
        chi.append(-SCALE*np.einsum('ij,aji->a', deriv, z).real)
    return e-e0, e[0]-e0-kt*np.log(partition), moment, np.array(chi).T


def compare(space, out, origin=(.72, -.39, .81), field=(1.21, -.7, 3.4), temperature=17.):
    h, spin, orbital, mom = direct(space, out, origin)
    z = orbital+nist.G_ELECTRON*spin
    e, f, m, chi = response(h, z, temperature, field)
    obs = out.magnetic_response(temperature, field, origin)
    return dict(spin=abs(spin-out.spin).max(), orbital=abs(orbital-out.angular_momentum(origin)).max(),
                momentum=abs(mom-out.momentum).max(), zeeman=abs(out.zeeman(origin)-
                out.vectors.conj().T @ z @ out.vectors).max(), levels=abs(e-obs.levels_eh).max(),
                free=abs(f-obs.free_energy_eh), moment=abs(m-obs.moment_mu_b).max(),
                chi=abs(chi-obs.susceptibility_cm3_mol).max())


def values(out):
    result = out.spin_hamiltonian()
    print('g', result.principal_g, 'weight', result.min_weight, 'g residual', result.g_residual)
    if result.zfs is not None:
        print('D, E, residual cm^-1', result.zfs.D_cm, result.zfs.E_cm, result.zfs.residual_cm)
    r = out.magnetic_response(4., [0., 0., 7.])
    print('4K 7T along z', 'moment', r.moment_mu_b, 'chi', np.diag(r.susceptibility_cm3_mol))


def sensitivity(space, choice):
    """Vary the number of generators and common origin on identical orbitals."""
    roots = {k: range(1, len(sec.energy)+1) for k, sec in space.sectors.items()}
    full = dict(states=roots[0], lower=roots.get(-1, ()), higher=roots[1])
    for tag, selected in (('selected', choice), ('all', full)):
        out = space.project(**selected, magnetic=True, energy_model='projected_hf',
                            drop_linear=True, somf_device='cpu')
        fit = out.spin_hamiltonian()
        moved = out.spin_hamiltonian(origin=out.origin+np.array([1., -2., .5]))
        print(tag, 'states', len(out.energies), 'g', fit.principal_g, 'shifted g', moved.principal_g,
              'max g change', abs(moved.principal_g-fit.principal_g).max(),
              'D, E', (fit.zfs.D_cm, fit.zfs.E_cm) if fit.zfs else None, 'weight', fit.min_weight,
              'isolation', fit.isolation_eh)
        print('powder 2K, 7T', [out.powder_moment(2., 7., order=i) for i in (3, 7, 11)])


def timing():
    """Use synchronized CPU/GPU timings on identical UHF orbitals."""
    from time import perf_counter
    import cupy as cp

    def timed(fn, *args, **kwargs):
        cp.cuda.Device().synchronize()
        start = perf_counter()
        result = fn(*args, **kwargs)
        cp.cuda.Device().synchronize()
        return result, perf_counter()-start

    mf = reference()
    cpu = soc_response.multiplet_space(mf)
    gpu = soc_response.multiplet_space(mf.to_gpu())
    all_roots = dict(states=range(1, 23), lower=range(1, 21), higher=range(1, 7))
    for large, opts in ((False, CHOICE), (True, all_roots)):
        n = 256 if large else 4096
        b = np.random.default_rng(41).uniform(-7., 7., size=(n, 3))
        b[0] = 0.
        t = np.array([1., 4., 15., 77., 100., 300.])
        for tag, space in (('CPU', cpu), ('first', gpu), ('warm', gpu)):
            out, construct = timed(space.project, **opts, energy_model='projected_hf',
                                   magnetic=True, drop_linear=large, somf_device='cpu')
            _, single = timed(out.magnetic_response, 4., (.3, -.7, 1.3))
            curve, sweep = timed(out.field_scan, t, b)
            print(tag, len(out.energies), 'levels', n, 'fields', len(t), 'T',
                  'project', construct, 'single', single, 'scan', sweep)
            if tag == 'CPU':
                baseline = curve
            else:
                print('max differences', {k: abs(getattr(curve, k)-getattr(baseline, k)).max()
                      for k in ('levels_eh', 'populations', 'moment_mu_b', 'susceptibility_cm3_mol')})
        print('powder', out.powder_response([2., 4.], [0., 1., 7.], order=11))


def _doublet_assignment(space):
    """Water comparison only. Treat all 100 same-M columns formally as doublets.

    This assignment ignores their measured spin contamination. Construct
    the tensor from explicit single-excitation contractions independently
    of the spin projector. No production screening options are changed.
    """
    mol = space._mol
    sec = space.sectors[0]
    c = tuple(map(host, space._coeff))
    rho = sum(a[:, :o] @ a[:, :o].T for a, o in zip(c, mol.nelec))
    z = somf.somf_integrals(mol, rho, method='exact', device='cpu')
    origin = np.average(mol.atom_coords(), weights=mol.atom_charges(), axis=0)
    with mol.with_common_orig(origin):
        angular = mol.intor('int1e_cg_irxp', comp=3)
    x = host(sec._x[:100])
    size = len(x)+1
    soc = np.zeros((3, size, size))
    ang = np.zeros_like(soc)
    start = 0
    for s, (a, o) in enumerate(zip(c, mol.nelec)):
        stop = start+o*(mol.nao-o)
        y = x[:, start:stop].reshape(len(x), o, -1)
        start = stop
        for target, integrals in ((soc, (-1)**s*z), (ang, angular)):
            for dest, op in zip(target, a.T @ integrals @ a):
                # Antisymmetric spatial one-body matrices, real orbitals.
                dest[0, 1:] += np.einsum('ia,xia->x', op[:o, o:], y)
                dest[1:, 0] = -dest[0, 1:]
                dest[1:, 1:] += np.einsum('xia,ab,yib->xy', y, op[o:, o:], y, optimize=True)
                dest[1:, 1:] -= np.einsum('xia,ji,yja->xy', y, op[:o, :o], y, optimize=True)
    pauli = np.array([[[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]]])
    h = np.diag(np.repeat(np.r_[0., sec.energy[:100]], 2))
    hso = .5j*sum(np.kron(m, p) for m, p in zip(soc, pauli))
    _, u = np.linalg.eigh(h+hso)
    a = u[:, :2]
    field = -1j*np.kron(ang, np.eye(2))+.5*nist.G_ELECTRON*np.kron(np.eye(size), pauli)
    pair = a.conj().T @ field @ a
    pair -= .5*np.trace(pair, axis1=1, axis2=2)[:, None, None]*np.eye(2)
    gg = 2.*np.einsum('aij,bji->ab', pair, pair).real
    return 1000.*(np.sqrt(np.linalg.eigvalsh(gg))-nist.G_ELECTRON)


def water(device):
    """H2O+ in SI Table S1 of DOI 10.1021/acs.jctc.5c00514, common origin."""
    from pyscf import dft
    phi = np.deg2rad(109.62/2.)
    y, z = 1.1056*np.sin(phi), 1.1056*np.cos(phi)
    atom = [('O', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))]
    mol = gto.M(atom=atom, basis='def2-tzvp', spin=1, charge=1, verbose=0)
    mf = dft.UKS(mol, xc='b3lypg')
    mf.grids.level = 3
    mf.direct_scf_tol = 1.e-12
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=150)
    print(device, 'SCF total, <S^2>', mf.e_tot, mf.spin_square()[0])
    space = soc_response.multiplet_space(mf.to_gpu() if device == 'gpu' else mf, changes=[0])
    sec = space.sectors[0]
    print('unprojected doublet assignment, maximum <S^2> and ppt shifts',
          sec.s2[:100].max(), _doublet_assignment(space))
    for n in (1, 2, 20, 50, 100):
        for clean in (True, False):
            idx = np.flatnonzero(sec.s2[:n] < .85)+1 if clean else np.arange(n)+1
            if clean and len(idx) == n:
                continue
            # Deliberately include the low-weight directions for a sensitivity
            # check alongside the high-weight subset. All input energies stay fixed.
            tol = .5 if clean else 1.e-8
            out = space.project(states=idx, magnetic=True, somf_device='cpu', weight_tol=tol)
            fit = out.spin_hamiltonian()
            print('window', n, 'selected', len(idx), 'min weight', out.metadata['sectors'][0]['weights'][0],
                  'shifts, ppt', 1000*(fit.principal_g-nist.G_ELECTRON), 'parent', fit.min_weight)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--timing', action='store_true')
    mode.add_argument('--water', choices=['cpu', 'gpu'])
    args = parser.parse_args()
    if args.timing:
        return timing()
    if args.water:
        return water(args.water)
    for radical, choice in ((False, CHOICE), (True, RADICAL)):
        mf = reference(radical)
        space = soc_response.multiplet_space(mf)
        for model in ('tda', 'projected_hf'):
            print('H2O+' if radical else 'CH2', model)
            out = space.project(**choice, energy_model=model, magnetic=True, somf_device='cpu')
            values(out)
            print('determinant errors', compare(space, out))
        sensitivity(space, choice)


if __name__ == '__main__':
    main()
