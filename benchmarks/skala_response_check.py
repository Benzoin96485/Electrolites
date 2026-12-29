"""Skala 1.1 response controls on the same geometries as skala_check.py.

Run --reference in an independent CPU environment with Microsoft's package.
The archive stores scalar contractions, small tensors and excitation data.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES, reference_model


def _perturbation(mf, seed):
    """An occupied-virtual direction invariant under orbital sign changes."""
    rng = np.random.default_rng(seed)

    def block(c, occ):
        a, b = c[:, occ > 0], c[:, occ == 0]
        h = rng.normal(size=(len(c), len(c)))
        x = a @ (a.T @ h @ b) @ b.T
        return x + x.T

    if mf.mo_coeff.ndim == 2:
        d = block(mf.mo_coeff, mf.mo_occ)
    else:
        d = np.stack([block(c, o) for c, o in zip(mf.mo_coeff, mf.mo_occ)])
    return d/np.linalg.norm(d)


def contractions(mf):
    """Probe J+XC, mixed second derivatives and their finite differences."""
    d, e = (_perturbation(mf, seed) for seed in (1, 2))
    kernel = mf.gen_response(hermi=1)
    a, b = kernel(d), kernel(e)
    dm = mf.make_rdm1()
    differences = []
    for h in (.004, .002, .001, .0001):
        p, q = [mf.get_veff(mf.mol, dm+step*d) for step in (-h, h)]
        differences.append((h, float(np.max(abs((q-p)/(2*h)-a)))))
    return dict(norms=[float(np.linalg.norm(v)) for v in (a, b)],
                products=[[float((v*x).sum()) for v in (a, b)] for x in (d, e)], fd=differences)


def _orbital_basis(mf):
    """Explicit spin and AO batches for the small dense reference only."""
    co, occ, energies = (np.asarray(getattr(mf, s)) for s in ('mo_coeff', 'mo_occ', 'mo_energy'))
    if occ.ndim == 1:
        co, occ, energies = co[None], occ[None], energies[None]
    gaps, pairs = [], []
    for s, (c, o, eps) in enumerate(zip(co, occ, energies)):
        for i in np.where(o > 0)[0]:
            for a in np.where(o == 0)[0]:
                v = np.zeros((len(co), len(c), len(c)))
                v[s] = np.outer(c[:, a], c[:, i])
                pairs.append(v)
                gaps.append(eps[a]-eps[i])
    return np.array(gaps), np.stack(pairs)


def _dense_spectrum(gaps, h, matrix, spin, triplet=False):
    """Build both A and A+B from a spin-adapted orbital Hessian."""
    scale = 1 if spin else 2
    a = np.diag(gaps) + .5*matrix
    w, vec = np.linalg.eigh(.5*(a+a.T))
    dipole = (h.T @ vec[:, :3]) * np.sqrt(scale)
    f = np.zeros(3) if triplet else (2./3)*w[:3]*(dipole**2).sum(0)
    stat = np.diag(gaps)+matrix
    result = dict(energies=w[:3].tolist(), strengths=f.tolist(),
                  skew=float(np.max(abs(a-a.T))),
                  min_static=float(np.linalg.eigvalsh(.5*(stat+stat.T))[0]))
    if not triplet:
        result['alpha'] = (2*scale*h.T @ np.linalg.solve(stat, h)).tolist()
    return result


def dense(mf, model, finite_difference=False, *, spectrum=_dense_spectrum):
    """Independent Microsoft HVP or central differences of its AO potentials."""
    from skala.pyscf.dft import SkalaUKS
    spin = mf.mol.spin
    gaps, pairs = _orbital_basis(mf)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    h = np.einsum('kspq,xpq->kx', pairs, r)
    if spin:
        ref = mf
    else:
        # Work entirely in the two-spin AO basis, including for closed shells.
        ref = SkalaUKS(mf.mol, model)
        ref.grids = mf.grids
        ref.mo_coeff = np.stack((mf.mo_coeff, mf.mo_coeff))
        ref.mo_occ = np.stack((mf.mo_occ, mf.mo_occ))*.5
        ref.mo_energy = np.stack((mf.mo_energy, mf.mo_energy))
    dm = ref.make_rdm1()
    kernel = ref.gen_response(hermi=1)
    spectra = {}
    for channel in (['unrestricted'] if spin else ['singlet', 'triplet']):
        triplet = channel == 'triplet'
        q = pairs if spin else pairs*np.array([1., -1. if triplet else 1.])[None, :, None, None]
        cols = []
        for vector in q:
            d = vector + vector.swapaxes(-1, -2)
            if finite_difference:
                step = .002/np.linalg.norm(d)
                v0, v1 = (ref.get_veff(ref.mol, dm+t*d) for t in (-step, step))
                dv = (v1-v0)/(2*step)
            else:
                dv = kernel(d)
            cols.append(np.einsum('kspq,spq->k', q, dv)/(1 if spin else 2))
        spectra[channel] = spectrum(gaps, h, np.stack(cols, axis=1), spin, triplet)
    return spectra


def finite_field(mf):
    """Fully relax each field from the same zero-field density."""
    mol = mf.mol
    r = mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mol.atom_charges() @ mol.atom_coords()
    dm = mf.make_rdm1()
    core = mf.get_hcore()
    rows = []
    for h in (.004, .002, .001):
        dipoles, energies = [], []
        for i in range(3):
            for step in (-h, h):
                trial = mf.copy()
                trial.chkfile = None
                trial.get_hcore = lambda *args: core+step*r[i]
                trial.kernel(dm0=dm)
                if not trial.converged:
                    raise RuntimeError(f'finite field {i} {step} did not converge')
                p = np.asarray(trial.make_rdm1())
                mu = nuclear - np.einsum('xij,ji->x', r, p.sum(0) if p.ndim == 3 else p)
                dipoles.append(mu.tolist())
                energies.append(float(trial.e_tot-step*nuclear[i]))
        rows.append(dict(step=h, dipoles=dipoles, energies=energies))
    return rows


def electrolites_results(mf, basis):
    result = mf.polarizability()
    result.pop('frequency', None)
    result['dipole_dipole'] = result['dipole_dipole'].tolist()
    tda = {}
    for channel in (['unrestricted'] if mf.mol.spin else ['singlet', 'triplet']):
        td = mf.TDA()
        if not mf.mol.spin:
            td.singlet = channel == 'singlet'
        e, _ = td.kernel(nstates=3)
        tda[channel] = dict(energies=e.tolist(), strengths=td.oscillator_strength().tolist(),
                            residuals=td.residuals.tolist())
    result['tda'] = tda
    if basis == 'def2-svp':
        result['fields'] = finite_field(mf)
    return result


def paired_density(mf, checkpoint):
    """Separate density and backend changes with one fixed UKS tangent."""
    from electrolites import skala
    other = skala.ks(mf.mol, checkpoint, device='cpu', level=mf.grids.level)
    other.kernel(dm0=other.get_init_guess())
    if not other.converged:
        raise RuntimeError('paired CPU SCF failed')
    d = _perturbation(other, 1)
    p, q = other.make_rdm1(), mf.make_rdm1()
    pp, qp = (source.xc_response(p, d) for source in (other, mf))
    pq, qq = (source.xc_response(q, d) for source in (other, mf))
    return dict(density_norm=float(np.linalg.norm(p-q)),
                same_density=[float(np.linalg.norm(x-y)) for x, y in ((pp, qp), (pq, qq))],
                same_backend=[float(np.linalg.norm(x-y)) for x, y in ((pp, pq), (qp, qq))],
                combined=float(np.linalg.norm(pp-qq)))


def calculation(atom, spin, basis, level, model, options):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    if options.reference:
        from skala.pyscf.dft import SkalaRKS, SkalaUKS
        mf = (SkalaUKS if spin else SkalaRKS)(mol, model)
        mf.grids.level = level
    else:
        from electrolites import skala
        mf = skala.ks(mol, options.checkpoint, device=options.device, level=level)
    mf.conv_tol, mf.conv_tol_grad = 1.e-8, 1.e-6
    mf.kernel(dm0=mf.get_init_guess())
    if not mf.converged:
        raise RuntimeError('SCF failed')
    row = dict(atom=atom, spin=spin, basis=basis, level=level, ngrid=int(mf.grids.size),
               energy=float(mf.e_tot), response=contractions(mf))
    print(basis, level, spin, mf.e_tot, 'HVP', row['response'], flush=True)
    if level == 0:
        if options.reference:
            row['dense'] = dense(mf, model)
            if basis == 'sto-3g':
                row['dense_fd'] = dense(mf, model, finite_difference=True)
        else:
            row.update(electrolites_results(mf, basis))
            if options.cpu_checkpoint and basis == 'def2-svp':
                row['paired'] = paired_density(mf, options.cpu_checkpoint)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cpu-checkpoint', type=Path, help='paired density controls on a CUDA run')
    p.add_argument('--reference', action='store_true', help='use the official Microsoft package')
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    options = p.parse_args()
    if options.cpu_checkpoint and options.device != 'cuda':
        p.error('--cpu-checkpoint is for paired CUDA checks only')
    if options.reference and options.device != 'cpu':
        p.error('the independent reference uses the CPU checkpoint')
    model = reference_model(options.checkpoint) if options.reference else None
    packages = ['torch', 'pyscf'] + (['skala', 'dftd3'] if options.reference else ['pyscf-dispersion'])
    data = dict(versions={p: version(p) for p in packages}, device=options.device,
                reference=options.reference, cases={})
    for basis, level in [('sto-3g', 0), ('def2-svp', 0), ('def2-svp', 1)]:
        for name, atom, spin in MOLECULES:
            case = calculation(atom, spin, basis, level, model, options)
            key = f'{name}-{basis}-{level}'
            data['cases'][key] = case
            print(key, case.get('dense', case.get('tda')), flush=True)
            options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
