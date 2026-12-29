"""Compare Skala Casida roots and driven response with full block equations."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES, reference_model
from benchmarks.skala_response_check import dense

FREQUENCIES = (0., .05, .08, .08j, .3j)


def positive_modes(gaps, matrix):
    """Diagonalize the complete doubled problem and retain the positive modes."""
    b = .25*(matrix+matrix.T)
    a = b+np.diag(gaps)
    liouvillian = np.block([[a, b], [-b, -a]])
    w, v = np.linalg.eig(liouvillian)
    if np.max(abs(w.imag)) > 1.e-10:
        raise ValueError('complex reference excitation')
    w, v = w.real, v.real
    n = len(gaps)
    order = np.argsort(w)
    np.testing.assert_allclose(w[order[:n]], -w[order[:n-1:-1]], atol=1.e-10, rtol=0)
    w = w[order[n:]]
    x, y = np.split(v[:, order[n:]], 2)
    metric = (x*x-y*y).sum(axis=0)
    if min(metric) <= 0 or min(w) <= 0:
        raise ValueError('reference has a negative norm or nonpositive excitation')
    return liouvillian, w, x, y, metric


def full_blocks(gaps, h, matrix, spin, triplet):
    """Solve the nonsymmetric doubled eigenproblem and complex driven systems."""
    scale = 1 if spin else 2
    n = len(gaps)
    liouvillian, w, x, y, metric = positive_modes(gaps, matrix)
    t = np.sqrt(scale)*(h.T @ (x+y))/np.sqrt(metric)
    f = np.zeros(n) if triplet else (2./3)*w*(t**2).sum(axis=0)
    result = dict(energies=w[:3].tolist(), strengths=f[:3].tolist(),
                  deexcitation=((y*y).sum(0)/metric)[:3].tolist(),
                  skew=float(np.max(abs(matrix-matrix.T))))
    if not triplet:
        tensors = []
        for frequency in FREQUENCIES:
            z = np.linalg.solve(liouvillian-frequency*np.eye(2*n), np.vstack((-h, h)))
            alpha = -scale*h.T @ (z[:n]+z[n:])
            spectral = (t*(2*w/(w*w-frequency**2))) @ t.T
            np.testing.assert_allclose(alpha, spectral, atol=2.e-9, rtol=0)
            tensors.append(dict(alpha=alpha.real.tolist(),
                                spectral_error=float(np.max(abs(alpha-spectral)))))
        result['response'] = tensors
    return result


def native(mf):
    result = {}
    for channel in (['unrestricted'] if mf.mol.spin else ['singlet', 'triplet']):
        td = mf.TDDFT()
        if not mf.mol.spin:
            td.singlet = channel == 'singlet'
        e, xy = td.kernel(nstates=3)
        y2 = ([float(sum(np.sum(v*v) for v in y)) for _, y in xy] if mf.mol.spin
              else [float(2*np.sum(y*y)) for _, y in xy])
        row = dict(energies=e.tolist(), strengths=td.oscillator_strength().tolist(),
                   deexcitation=y2, residuals=td.residuals.tolist())
        if channel != 'triplet':
            tensors = []
            for frequency in FREQUENCIES:
                data = mf.polarizability(frequency)
                tensors.append(dict(alpha=data['dipole_dipole'].tolist(), residual=data['residual'],
                                    reciprocity_error=data['reciprocity_error']))
            row['response'] = tensors
        result[channel] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', action='store_true')
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    options = p.parse_args()
    if options.reference and options.device != 'cpu':
        p.error('the independent reference uses the CPU checkpoint')
    model = reference_model(options.checkpoint) if options.reference else None
    packages = ['torch', 'pyscf'] + (['skala', 'dftd3'] if options.reference else ['pyscf-dispersion'])
    data = dict(versions={p: version(p) for p in packages}, device=options.device,
                reference=options.reference, level=0,
                frequencies=[[f.real, f.imag] for f in FREQUENCIES], cases={})
    for basis in ('sto-3g', 'def2-svp'):
        for name, atom, spin in MOLECULES:
            mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
            if options.reference:
                from skala.pyscf.dft import SkalaRKS, SkalaUKS
                mf = (SkalaUKS if spin else SkalaRKS)(mol, model)
                mf.grids.level = 0
            else:
                from electrolites import skala
                mf = skala.ks(mol, options.checkpoint, device=options.device, level=0)
            mf.conv_tol, mf.conv_tol_grad = 1.e-8, 1.e-6
            mf.kernel(dm0=mf.get_init_guess())
            if not mf.converged:
                raise RuntimeError('SCF failed')
            key = f'{name}-{basis}'
            print(key, mf.e_tot, flush=True)
            result = dense(mf, model, spectrum=full_blocks) if options.reference else native(mf)
            data['cases'][key] = dict(atom=atom, spin=spin, basis=basis, ngrid=int(mf.grids.size),
                                      energy=float(mf.e_tot), channels=result)
            print(key, {k: v['energies'] for k, v in result.items()}, flush=True)
            options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
