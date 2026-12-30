"""Distinguish orbital sensitivity and CUDA response errors near an NH2 pole."""
import json

import numpy as np
from pyscf import scf
from scipy.optimize import newton

from benchmarks.cc2_response import defect, molecule
from electrolites._population import host
from electrolites.cc2_quadratic import hyperpolarizability
from electrolites.cc2_response import CC2

SHIFTS = [.071, .071+.005j, .05]


def pole(q):
    """Follow the isolated lowest real eigenvalue of the folded Jacobian."""
    d = q.cc.direct
    a, b, c, g = map(host, (d.a, d.b, d.c, d.gap))

    def residual(z):
        vals = np.linalg.eigvals(a-b @ (c/(g-z)[:, None]))
        lowest = vals[np.argmin(vals.real)]
        if abs(lowest.imag) > 1.e-9 or abs(lowest.real-z) > .02:
            raise ArithmeticError('expected a real isolated low root')
        return lowest.real-z

    return newton(residual, .07, tol=1.e-13)


def refine(mf):
    """Reoptimize the two input densities by the same tight host procedure."""
    start = mf.make_rdm1()
    trial = scf.UHF(mf.mol).run(dm0=start, conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=200)
    if not trial.converged:
        raise RuntimeError('tight SCF failed')
    best = trial.copy()
    for _ in range(40):
        if defect(best) < 1.e-13:
            break
        trial.mo_energy, trial.mo_coeff = trial.eig(trial.get_fock(), trial.get_ovlp())
        if defect(trial) < defect(best):
            best = trial.copy()
    best.e_tot = best.energy_tot()
    return best


def compare():
    cpu = molecule('nh2', '6-31g')
    gpu = molecule('nh2', '6-31g', gpu=True)
    replay = gpu.to_cpu()
    refs = {}
    for name, mf, dev, key in [
            ('cpu', cpu, 'cpu', 'cpu'),
            ('same', cpu, 'gpu', 'cpu'),
            ('fresh', gpu, 'gpu', 'cpu'),
            ('replay', replay, 'cpu', 'fresh'),
            ('tight', refine(cpu), 'cpu', 'tight'),
            ('tight_replay', refine(replay), 'cpu', 'tight')]:
        q = CC2(mf, device=dev, solver='direct', frozen=1, auxbasis='def2-svp-ri')
        root = pole(q)
        result = hyperpolarizability(q, [(w, w) for w in SHIFTS], derivatives=True)
        b, du = result['beta'], result['dbeta_du']
        refs[name] = root, b, du
        z, ref, dr = refs[key]
        err = abs(du-dr).max(axis=(1, 2, 3))
        peak = abs(dr).max(axis=(1, 2, 3))
        yield dict(name=name, reference=key, pole=root, delta=root-z,
                   defect=defect(replay if name == 'fresh' else mf),
                   residual=result['residual'], maximum=peak.tolist(),
                   beta_error=abs(b-ref).max(axis=(1, 2, 3)).tolist(),
                   slope_error=err.tolist(), relative=(err/peak).tolist())


if __name__ == '__main__':
    for row in compare():
        print(json.dumps(row), flush=True)
