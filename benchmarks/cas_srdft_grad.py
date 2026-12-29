"""Reoptimized, overlap-tracked two-step checks of CAS-srDFT nuclear gradients.

python -m benchmarks.cas_srdft_grad
python -m benchmarks.cas_srdft_grad --cases water --all
python -m benchmarks.cas_srdft_grad --cases water-df o2-df --gpu

The displacement calculations evaluate energies only. All gradients are in
Hartree/Bohr, coordinates of the inputs below in Angstrom.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import df, fci, gto, mcscf

from electrolites.cas_srdft import CASsrDFT
from electrolites._population import host


SYSTEMS = {
    'h2': ('H 0 0 0; H 0 0 1.31', 0, 2, 2),
    'lih': ('Li 0 0 0; H 0 0 1.55', 0, 2, 2),
    'beh': ('Be 0 0 0; H 0 0 1.30', 1, 3, 3),
    'water': ('O 0 0 .12; H 0 .757 -.47; H .13 -.76 -.44', 0, 4, 4),
    'o2': ('O 0 0 0; O 0 0 1.21', 2, 4, 6),
}
CASES = {
    'h2': ('h2', dict(xc='srLDA')),
    'beh': ('beh', dict(xc='srLDA', correlation='VWN5')),
    'lih-sa': ('lih', dict(xc='srPBE', weights=(.7, .3))),
    'water': ('water', dict(xc='srPBE0')),
    'o2': ('o2', dict(xc='srPBE0')),
    'o2-free': ('o2', dict(xc='srPBE0', mu=.7, exchange='spinfree')),
    'water-df': ('water', dict(xc='srPBE0', fit=True)),
    'o2-df': ('o2', dict(xc='srPBE0', fit=True)),
    'soft-df': ('water', dict(xc='srPBE', mu=.1, fit=True)),
}


def solve(case, *, gpu=False, level=1, basis='6-31g', initial=None, delta=None, **kwargs):
    system, config = CASES[case]
    options = {**config, **kwargs}
    atom, spin, ncas, ne = SYSTEMS[system]
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    if delta is not None:
        mol.set_geom_(mol.atom_coords()+delta, unit='Bohr')
    fit = options.pop('fit', False)
    aux = df.make_auxbasis(mol) if fit else None
    if gpu:
        from gpu4pyscf import scf
    else:
        from pyscf import scf
    mf = (scf.ROHF if spin else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis=aux)
    mf.run(conv_tol=1.e-11)
    if not mf.converged:
        raise RuntimeError('reference SCF failed')
    if gpu:
        from electrolites import casscf_gpu
        mc = casscf_gpu.CASSCF(mf, ncas, ne, auxbasis=aux, density_fit=fit)
    else:
        mc = mcscf.CASSCF(mf, ncas, ne)
    weights = options.pop('weights', None)
    if weights is not None:
        mc.fix_spin_(ss=.5*spin*(.5*spin+1)).state_average_(list(weights))
    sr = CASsrDFT(mc, **options)
    sr.grids.level = level
    sr.conv_tol, sr.conv_tol_grad, sr.conv_tol_v = 1.e-11, 1.e-7, 2.e-7
    if initial is None:
        sr.run()
    else:
        # Carry the previous orbitals over as a guess only. The optimized
        # energy and CI vectors are always recomputed at the new geometry.
        c = initial.mo_coeff
        w, u = np.linalg.eigh(c.T @ mol.intor_symmetric('int1e_ovlp') @ c)
        mo = c @ (u/np.sqrt(w)) @ u.T
        ci = [x.copy() for x in initial._list(initial.ci)]
        sr.run(mo, ci if initial.averaged else ci[0])
    if not sr.converged:
        raise RuntimeError(f'{case} failed to converge {sr.history[-1]}')
    return sr


def overlaps(s, t):
    """Absolute many-electron overlaps across geometries, including the core."""
    ao = gto.intor_cross('int1e_ovlp', s.base.mol, t.base.mol)
    n, a = s.mc.ncore, s.mc.ncas
    o = s.mo_coeff[:, :n+a].T @ ao @ t.mo_coeff[:, :n+a]
    core, active = o[:n, :n], o[n:, n:]
    if n:
        active = active - o[n:, :n] @ np.linalg.solve(core, o[:n, n:])
    return [float(abs(np.linalg.det(core)**2 * fci.addons.overlap(
        host(x), host(y), a, s.mc.nelecas, s=active)))
        for x, y in zip(s._list(s.ci), t._list(t.ci))]


def rank(sr):
    """Rank used by the actual optimizers, which can differ between libraries."""
    from pyscf.mcscf.df import _DFCAS
    if not isinstance(sr.mc, _DFCAS):
        return None
    fit = sr.mc.with_df
    if sr.gpu and fit._build()[1]['tag'] == 'eig':
        from gpu4pyscf.mp.dfmp2_addons import CONFIG_THRESH_LINDEP
        w = np.linalg.eigvalsh(fit.auxmol.intor('int2c2e'))
        return int((w > CONFIG_THRESH_LINDEP).sum())
    return int(fit.get_naoaux())


def finite_differences(case, sr, direction, h=.002, **options):
    slopes = []
    minimum = 1.
    ref = rank(sr)
    for step in (h, h/2):
        values = []
        for sign in (1., -1.):
            shifted = solve(case, initial=sr, delta=sign*step*direction, **options)
            minimum = min(minimum, *overlaps(sr, shifted))
            if rank(shifted) != ref:
                raise RuntimeError('the retained metric rank changed on displacement')
            if minimum < .99:
                raise RuntimeError(f'root or determinant changed, overlap {minimum}')
            values.append(shifted.e_tot)
        slopes.append(float((values[0]-values[1])/(2*step)))
    return slopes, (4*slopes[1]-slopes[0])/3, minimum


def benchmark(case, all_axes, **options):
    start = perf_counter()
    sr = solve(case, **options)
    grad = sr.nuc_grad_method()
    t = perf_counter()
    g = grad.kernel()
    if sr.gpu:
        import cupy as cp
        cp.cuda.get_current_stream().synchronize()
    done = perf_counter()
    records = []
    for i, k in (np.ndindex(g.shape) if all_axes else [(1, 2)]):
        x = np.zeros_like(g)
        x[i, k] = 1.
        slopes, fd, overlap = finite_differences(case, sr, x, **options)
        records.append(dict(atom=i, axis=k, central=slopes, extrapolated=fd,
                            error=fd-g[i, k], min_overlap=overlap))
    result = dict(case=case, options=options, energy=sr.e_tot, gradient=g.tolist(),
                  rank=rank(sr), components={k: v.tolist() for k, v in grad.components.items()},
                  residuals=grad.residuals, translation=float(abs(g.sum(axis=0)).max()),
                  optimize_sec=t-start, gradient_sec=done-t, fd_sec=perf_counter()-done,
                  comparisons=records, max_error=max(abs(v['error']) for v in records))
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES))
    parser.add_argument('--level', default=1, type=int)
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--all', action='store_true', help='every Cartesian component')
    args = parser.parse_args()
    for name in args.cases:
        benchmark(name, args.all, level=args.level, basis=args.basis, gpu=args.gpu)
