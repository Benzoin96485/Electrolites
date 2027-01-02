"""Probe relaxed TDA/Casida densities with independent one-electron operators.

The Microsoft CPU calculation uses new SCFs and dense response matrices
for each sign and each step. Both spin sectors and both eigenproblems
use the same SCF for each sample. No derivative of a TD equation enters
the reference.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES, reference_model
from benchmarks.skala_cubic_check import _minimum
from benchmarks.skala_hessian_check import _scf
from benchmarks.skala_response_check import dense
from benchmarks.skala_tda_check import _det_overlap, _full_spectrum, _project, _spectrum


def operators(mol):
    """Fixed real symmetric probes, normalized in the AO basis."""
    rng = np.random.default_rng(50187)
    x = rng.normal(size=(2, mol.nao, mol.nao))
    x += x.transpose(0, 2, 1)
    a, b = x/np.linalg.norm(x, axis=(1, 2))[:, None, None]
    yield 'common', np.stack((a, a))
    yield 'local', np.stack((b, b))
    if mol.spin:
        zero = np.zeros_like(a)
        yield 'alpha', np.stack((a, zero))
        yield 'beta', np.stack((zero, b))


def _perturb(mf, matrix):
    """Apply a constant spin potential to both the Fock and energy."""
    trial = mf.copy()
    trial.chkfile = None
    core = mf.get_hcore()
    if not mf.mol.spin:
        matrix = matrix[0]
    trial.get_hcore = lambda *args: core+matrix
    if mf.mol.spin:
        # UKS.energy_elec assumes a spin-free core. Keep the original
        # KS energy and add exactly one contraction with each block.
        def energy_elec(dm=None, h1e=None, vhf=None):
            if dm is None:
                dm = trial.make_rdm1()
            e, e2 = mf.energy_elec(dm, core, vhf)
            return e+np.einsum('sij,sji->', dm, matrix), e2
        trial.energy_elec = energy_elec
    trial.kernel(dm0=mf.make_rdm1())
    if not trial.converged or _minimum(mf, trial) < .999:
        raise RuntimeError('displaced ground state lost')
    return trial


def _spectrum_pair(*args):
    return {'tda': _spectrum(*args), 'casida': _full_spectrum(*args)}


def _reference(mf, model):
    ref = dense(mf, model, spectrum=_spectrum_pair)
    probes = {}
    for key, v in operators(mf.mol):
        series = []
        for h in (.002, .001, .0005):
            for step in (-h, h):
                trial = _perturb(mf, step*v)
                result = dense(trial, model, spectrum=_spectrum_pair)
                overlap = _det_overlap(mf, trial)
                point = dict(step=step, energy=float(trial.e_tot))
                for channel, spectra in result.items():
                    for method, row in spectra.items():
                        left = ref[channel][method]['vectors']
                        match = _project(left, row['vectors'], overlap, method == 'casida')
                        s = np.abs(match['similarity' if method == 'casida' else 'overlap'])
                        if s[0, 0] < .99 or s[1, 1] < .99 or row['lowest'] < .05:
                            raise RuntimeError(f'check displaced roots for {channel} {method}')
                        point[channel+'_'+method] = row['energies'][:2]
                series.append(point)
            print(key, h, flush=True)
        probes[key] = series
    return probes


def _analytic(mf):
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    data = {}
    channels = [('unrestricted', None)] if mf.mol.spin else [('singlet', True), ('triplet', False)]
    for channel, singlet in channels:
        for method, td in [('tda', mf.TDA()), ('casida', mf.TDDFT())]:
            td.singlet = singlet
            td.conv_tol = 3.e-7
            td.chkfile = None
            td.kernel(nstates=3)
            driver = td.Gradients(tol=1.e-8)
            roots = []
            for state in (1, 2):
                z = driver.state_density(state)
                forward = driver.relaxed_dipole(state, return_info=True)
                mu = -np.einsum('xij,sji->x', r, z['difference'])
                t = np.einsum('xij,sji->x', r, z['transition'])
                row = {k: v for k, v in z.items() if np.ndim(v) == 0}
                row.update(dipole_error=float(np.max(abs(mu-forward['difference_dipole']))),
                           transition_error=float(np.max(abs(t-td.transition_dipole()[state-1]))))
                for key, v in operators(mf.mol):
                    row[key] = [float((v*z[name]).sum()) for name in
                                ('ground', 'total', 'difference', 'unrelaxed_difference')]
                roots.append(row)
            data[channel+'_'+method] = roots
            print(channel, method, roots[0]['dipole_error'], flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--case', choices=[t[0] for t in MOLECULES])
    args = p.parse_args()
    if args.reference and args.device != 'cpu':
        p.error('use the Microsoft CPU checkpoint for --reference')
    model = reference_model(args.checkpoint) if args.reference else None
    packages = ('pyscf', 'torch', 'skala' if args.reference else 'pyscf-dispersion')
    data = dict(versions={k: version(k) for k in packages}, device=args.device,
                reference=args.reference, cases={})
    for name, atom, spin in MOLECULES:
        if args.case and args.case != name:
            continue
        mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
        mf = _scf(mol, args, 0, model)
        print(name, mf.e_tot, flush=True)
        data['cases'][name] = dict(atom=atom, spin=spin, ngrid=int(mf.grids.size),
                                  ground=float(mf.e_tot),
                                  data=_reference(mf, model) if args.reference else _analytic(mf))
        args.out.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
