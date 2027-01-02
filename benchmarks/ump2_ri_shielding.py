"""Independent magnetic energy slopes of unrestricted RI-MP2 on a doublet."""
import argparse
import json

import numpy as np
from pyscf import gto, lib, scf
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import mp2_magnetic as mag
from .mp2_gaussian_shielding import operators
from .mp2_shielding import AXIS, ORIGIN, POINT, SPIN, _basis, field, slopes

NH2 = 'N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13'
AUX = 'def2-svp-ri'


def orbitals(mf, h, s, j, k):
    """Optimize complex UHF with independent Coulomb and exchange integrals."""
    dm = mf.make_rdm1().astype(complex)
    diis = lib.diis.DIIS()
    occ = mf.mol.nelec
    for it in range(150):
        f = h + np.einsum('pqrs,sr->pq', j, dm.sum(0)) - np.einsum('pqrs,tqr->tps', k, dm)
        err = f @ dm @ s
        err -= err.conj().transpose(0, 2, 1)
        residual = np.max(abs(err))
        if residual > 1.e-8:
            f = diis.update(f, err)
        orb = [eigh(fs, s) for fs in f]
        o = [c[:, :n] for (e, c), n in zip(orb, occ)]
        dm = np.array([co @ co.conj().T for co in o])
        if residual < 3.e-13:
            break
    else:
        raise RuntimeError(f'complex UHF failed to converge, {residual:.1e}')
    return dm, orb


def energy(mf, h, s, j, k, g, frozen=0):
    """Full complex four-index MO transformation after reoptimizing both spins."""
    occ = mf.mol.nelec
    dm, orb = orbitals(mf, h, s, j, k)
    hf = .5*np.trace(dm @ h, axis1=-2, axis2=-1).sum().real+mf.mol.energy_nuc()
    hf += .5*sum(e[:n].sum() for (e, c), n in zip(orb, occ))
    out = np.array([hf, 0., 0.])
    rng = np.random.default_rng(113)
    blocks = []
    for (e, c), n in zip(orb, occ):
        c *= np.exp(1j*rng.normal(size=len(e)))
        blocks.append((c[:, frozen:n], c[:, n:].conj(), e[frozen:n, None]-e[n:]))
    for x, y in ((0, 1), (0, 0), (1, 1)):
        a, p, da = blocks[x]
        b, q, db = blocks[y]
        v = np.einsum('pqrs,pa,qi,rb,sj->ijab', g, p, a, q, b, optimize=True)
        t = v/(da[:, None, :, None]+db[None, :, None, :])
        if x == y:
            out[2] += .5*np.vdot(v-v.swapaxes(-1, -2), t).real
        else:
            out[1] = np.vdot(v, t).real
    return out


def check(method='ri-jk', gauge='giao', *, frozen=1, width=0., c_os=1.2, c_ss=.4,
          step=.002, level=4, gpu=False):
    m = gto.M(atom=NH2, unit='bohr', spin=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(m)
    if method != 'exact':
        mf = mf.density_fit(auxbasis='weigend', only_dfj=method == 'ri-j')
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    if gpu:
        from electrolites import fastdfj  # noqa: F401  GPU4PySCF direct K for RI-J
    ref = mf.to_gpu() if gpu else mf
    x = mag.shielding(ref, origin='giao' if gauge == 'giao' else ORIGIN, tol=1.e-11,
                      frozen=frozen, auxbasis=AUX, c_os=c_os, c_ss=c_ss, points=POINT,
                      magnetization=width or 'point')
    if width:
        probe = operators(m, gauge, AXIS, POINT, ORIGIN, width, level, False)
        f = slopes(mf, gauge, AUX, frozen, _basis(m), ORIGIN, AXIS, probe, evaluate=energy)
    else:
        f = field(mf, gauge, AUX, frozen, POINT, ORIGIN, evaluate=energy)
    y = (4*f(step/2)-f(step))/3*nist.ALPHA**2*1.e6
    out = dict(method=method, frozen=frozen, gauge=gauge, gpu=gpu, c_os=c_os, c_ss=c_ss,
               width=width, level=level, step=step)
    for key, value in [('scf', y[0]), ('corr', c_os*y[1]+c_ss*y[2])]:
        out[key+'_value'] = float(value)
        out[key] = float(abs(AXIS @ x[key][0] @ SPIN-value))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=('exact', 'ri-j', 'ri-jk'), default='ri-jk')
    cli.add_argument('--gauge', choices=('giao', 'common'), default='giao')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--width', type=float, default=0.)
    cli.add_argument('--c-os', type=float, default=1.2)
    cli.add_argument('--c-ss', type=float, default=.4)
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
