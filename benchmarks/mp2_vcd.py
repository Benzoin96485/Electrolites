"""Independent normalized-determinant tests and MP2/cc-pVDZ spectrum of (P)-H2O2.

Run python -m benchmarks.mp2_vcd --determinants or --spectrum [--gpu].
The finite-difference code uses reoptimized complex RHF orbitals, explicit
CI coefficients and nonorthogonal determinant overlaps. It has no dependency
on the analytic electronic-response machinery.
"""
import argparse
from itertools import combinations
import json

import numpy as np
from pyscf import gto, mp, scf

from benchmarks.efg_hfc_grad import TightDIIS
from electrolites import mp2_vcd

# Cartesian coordinates in bohr from the Crawford group MP2 AAT benchmark.
PEROXIDE = """H -1.780954530308296   1.411647335546379   0.872055376436941
H  1.780954530308296  -1.411647335546379   0.872055376436941
O -1.371214332646589  -0.115525249760340  -0.054947416764017
O  1.371214332646589   0.115525249760340  -0.054947416764017"""
WATER = """O  0.000000000000  0.000000000000 -0.143225816552
H  0.000000000000  1.638036840407  1.136548822547
H  0.000000000000 -1.638036840407  1.136548822547"""
MASS = [1.00782503223]*2+[15.99491461957]*2


def reference(geometry=PEROXIDE, basis='sto-3g', *, gpu=False):
    mol = gto.M(atom=geometry, unit='Bohr', basis=basis, verbose=0)
    mf = solve(mol)
    return mf.to_gpu() if gpu else mf


def solve(mol, h=None, dm=None):
    mf = scf.RHF(mol)
    mf.DIIS = TightDIIS
    mf.direct_scf = False
    if h is not None:
        mf._eri = mol.intor('int2e', aosym='s1')
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-14, 1.e-11, 150
    mf.kernel(dm0=dm)
    # The host-only DIIS class is not part of the converged electronic state.
    del mf.DIIS
    if not mf.converged:
        raise RuntimeError('unconverged finite perturbation')
    return mf


def determinants(mf, frozen=0, *, phase=None, eri=None):
    """Normalized spin-string coefficients. Replacement slots retain their order."""
    mol = mf.mol
    no = mol.nelectron//2
    c, e = mf.mo_coeff, mf.mo_energy
    if phase is not None:
        c = c*np.exp(1j*np.asarray(phase))
    o, v = c[:, frozen:no], c[:, no:]
    delta = e[frozen:no, None]-e[no:]
    if eri is None:
        eri = mol.intor('int2e')
    g = np.einsum('pqrs,pa,qi,rb,sj->ijab', eri, v.conj(), o,
                  v.conj(), o, optimize=True)
    t = g/(delta[:, None, :, None]+delta[None, :, None, :])
    indices = np.arange(no)
    rows = [indices]
    singles = [(i, a) for i in range(no-frozen) for a in range(v.shape[1])]
    for i, a in singles:
        row = indices.copy()
        row[frozen+i] = no+a
        rows.append(row)
    same = []
    for i, j in combinations(range(no-frozen), 2):
        for a, b in combinations(range(v.shape[1]), 2):
            row = indices.copy()
            row[frozen+i], row[frozen+j] = no+a, no+b
            rows.append(row)
            same.append(t[i, j, a, b]-t[i, j, b, a])
    dim = len(rows)
    w = np.zeros((dim, dim), dtype=c.dtype)
    w[0, 0] = 1.
    end = len(singles)+1
    w[1:end, 1:end] = t.transpose(0, 2, 1, 3).reshape(end-1, end-1)
    w[0, end:] = w[end:, 0] = same
    return mol, c, np.asarray(rows), w/np.linalg.norm(w)


def overlap(left, right, *, metric=None):
    """Independent alpha and beta minors of the cross-geometry AO overlap."""
    m, c, rows, w = left
    n, u, cols, v = right
    if metric is None:
        metric = gto.intor_cross('int1e_ovlp', m, n)
    s = c.conj().T @ metric @ u
    d = np.linalg.det(s[rows[:, None, :, None], cols[None, :, None, :]])
    return np.vdot(w, d @ v @ d.T)


def finite(mf, direction, *, frozen=0, origin=(0., 0., 0.), step=.001, random=False):
    """Closed phase loops. Negative fields follow by time reversal."""
    mol = mf.mol
    rng = np.random.default_rng(715)

    def wave(m):
        return determinants(m, frozen, phase=rng.normal(size=mol.nao) if random else None)

    zero = wave(mf)
    with mol.with_common_orig(origin):
        b = -.5*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    op = np.concatenate((b, mol.intor('int1e_ipovlp', 3)))
    dm, h = mf.make_rdm1(), mf.get_hcore()
    xyz = mol.atom_coords()
    dz = mol.atom_charges()[:, None]*direction
    moving = [wave(solve(mol.set_geom_(xyz+s*step*direction, unit='Bohr', inplace=False)))
              for s in (-1., 1.)]

    def phase(x):
        u = overlap(zero, x)
        return u/abs(u)

    phases = list(map(phase, moving))
    out = []
    for a in op:
        field = wave(solve(mol, h+1j*step*a, dm.astype(complex)))
        p = phase(field)
        lo, hi = [r*overlap(x, field)*p.conjugate() for r, x in zip(phases, moving)]
        out.append((hi-lo).imag/(2*step**2))
    magnetic = np.array(out[:3])+.25*np.cross(xyz-origin, dz).sum(axis=0)
    momentum = 2*np.array(out[3:])+dz.sum(axis=0)
    return np.r_[magnetic, momentum]


def difference(mf, direction, frozen, step, field=None):
    """Independent nuclear and field stencil from PySCF MP2 total energies."""
    mol = mf.mol

    def single(with_field, k):
        new = mol.set_geom_(mol.atom_coords()+k*step*direction, unit='Bohr', inplace=False)
        if with_field is None:
            sc = solve(new)
            nuke = 0.
        else:
            h = scf.hf.get_hcore(new)+np.einsum('x,xij->ij', with_field,
                                                new.intor_symmetric('int1e_r', 3))
            sc = solve(new, h)
            nuke = -with_field @ (new.atom_charges() @ new.atom_coords())
        return mp.MP2(sc, frozen=frozen).run().e_tot+nuke

    if field is not None:
        weights = np.array([1., -8., 8., -1.])/(12*step)
        k = (-2, -1, 1, 2)
        energy = np.array([[single(s*step*field, t) for s in k] for t in k])
        return -(weights @ (energy-energy[0, 0]) @ weights)
    energy = np.array([single(None, t) for t in (-2, -1, 0, 1, 2)])
    force = np.array([1., -8., 0., 8., -1.]) @ (energy-energy[2])/(12*step)
    curvature = np.array([-1., 16., -30., 16., -1.]) @ (energy-energy[2])/(12*step**2)
    return force, curvature


def check(mf, frozen, point, gpu, step):
    direction = np.random.default_rng(231).standard_normal((mf.mol.natm, 3))
    direction /= np.linalg.norm(direction)
    r = mp2_vcd.tensors(mf.to_gpu() if gpu else mf, frozen=frozen, origin=point)
    pred = np.concatenate([np.einsum('ax,axy->y', direction, r[k]) for k in ('aat', 'apt_velocity')])
    a, b = [finite(mf, direction, frozen=frozen, origin=point, step=h, random=True)
            for h in (step, step*.5)]
    return dict(frozen=frozen, origin=point, step=step, raw=float(abs(a-pred).max()),
                refined=float(abs(b-pred).max()), error=float(abs((4*b-a)/3-pred).max()))


# Numeric controls only, MP2 columns of Shumberger et al. Tables 4-7
# (https://arxiv.org/pdf/2406.05196#page=17, decreasing frequency).
FREQUENCY = [3812.87, 3810.34, 1443.26, 1306.96, 920.51, 338.53]
STICKS = {
    'sto-3g': ([27.795, 60.122, 1.198, 45.301, 0.013, 118.958],
                [-73.296, 67.168, 21.26, -17.013, 0.46, 100.907]),
    '6-31g': ([2.533, 20.018, 0.256, 139.448, 1.248, 291.536],
               [22.911, -28.768, -12.826, 0.817, 2.47, 250.415]),
    '6-31g*': ([11.213, 50.167, 0.411, 136.651, 1.69, 222.557],
                [19.814, -29.131, -19.249, 12.799, -2.254, 216.812]),
    'cc-pvdz': ([13.757, 57.086, 0.106, 114.319, 1.292, 192.586],
                 [25.002, -38.44, -7.731, 4.499, -2.396, 143.478]),
}


def spectrum(gpu=False):
    """Use a common all-electron Hessian, then freeze the two oxygen 1s orbitals."""
    ref = reference(basis='cc-pvdz', gpu=gpu)
    data = mp2_vcd.kernel(ref, mass=MASS)
    yield dict(gradient=float(abs(data['gradient']).max()),
               frequency=float(abs(data['length']['frequency'][::-1]-FREQUENCY).max()))
    for basis, (ir, rot) in STICKS.items():
        if basis == 'cc-pvdz':
            mf = ref
        else:
            mol = gto.M(atom=PEROXIDE, unit='Bohr', basis=basis, cart=basis == '6-31g*',
                        verbose=0)
            mf = solve(mol)
            if gpu:
                mf = mf.to_gpu()
        result = mp2_vcd.kernel(mf, data['hessian'], frozen=2, mass=MASS)
        length = result['length']
        obs = length['rotatory_strength'][::-1]
        yield dict(basis=basis, cart=mf.mol.cart,
                   ir=float(abs(length['ir_intensity'][::-1]-ir).max()),
                   strength=float(abs(obs-rot).max()),
                   same_sign=bool(np.all(obs*rot > 0.)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--determinants', action='store_true')
    mode.add_argument('--spectrum', action='store_true')
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    if args.determinants:
        mf = reference()
        for frozen in (0, 2):
            for origin in ([0., 0., 0.], [3.3, -1.2, 2.1]):
                print(json.dumps(check(mf, frozen, origin, args.gpu, .002)), flush=True)
    else:
        for row in spectrum(args.gpu):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
