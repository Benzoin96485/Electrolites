"""D04 controls for the RHF and UHF dynamic MP2 response.

Run from the checkout with python -m benchmarks.mp2_dynamic.
See docs/M3_MP2_DYNAMIC.md for how to reproduce the ORCA controls.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import gto, scf

from benchmarks._mp2_floquet import PeriodicMP2, weak_coupling
from benchmarks.triplet_grad import _polish
from electrolites import mp2_dynamic, mp2_polar

AUX = 'def2-svp-ri'
DATA = Path(__file__).with_name('data')/'mp2_dynamic_orca7.json'
GEOM = ' 0 0 0; H .14 .72 .59; H -.15 -.65 .53'
UNAVAILABLE = 'ERROR: The requested analytical MP2 frequency-dependent polarizabilities are not available'
SCS = dict(c_os=1.12, c_ss=.92, auxbasis=AUX, frozen=1)


def reference(spin=0, basis='def2-svp'):
    mol = gto.M(atom=('N' if spin else 'O')+GEOM, basis=basis, spin=spin, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    return mf


def inputs():
    for spin in (0, 1):
        atom = ('N' if spin else 'O')+GEOM.replace('; ', '\n')
        for tag in ('hf', 'mp'):
            head = ('UHF' if spin else 'RHF')+(' RI-MP2 FrozenCore def2-SVP/C' if tag == 'mp' else '')
            more = '%mp2 Density relaxed end\n%method Z_Tol 1e-9 end\n' if tag == 'mp' else ''
            for suffix, expr in [('0', ''), ('r', ' Freq_r 0.08'), ('i', ' Freq_i 0.08')]:
                yield f'{spin}{tag}{suffix}', (
                    f'! {head} def2-SVP VeryTightSCF NoRI NoCOSX\n'
                    '%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 end\n'
                    f'{more}%elprop Polar true Origin 0,0,0 Tol 1e-9{expr} end\n'
                    f'* xyz 0 {spin+1}\n{atom}\n*\n')


def extract(folder, *, cases=inputs):
    data = {}
    for key, deck in cases():
        work = folder/key
        text = (work/'calc.out').read_text()
        if (work/'calc.inp').read_text() != deck or not re.search(r'Program Version 7\.0\.0\s', text):
            raise ValueError(f'{key} input or version mismatch')
        row = data[key] = dict(input=deck)
        done = 'ORCA TERMINATED NORMALLY' in text
        if 'mp' in key and key[-1] != '0':
            if done or UNAVAILABLE not in text:
                raise ValueError(f'{key} unexpected outcome, check this version')
            row['error'] = UNAVAILABLE
            continue
        echo = re.findall(r'^\| +\d+> (.*)$', text, re.M)
        if not done or echo[:-1] != deck.splitlines():
            raise ValueError(f'{key} incomplete calculation or different input')
        marker = 'The raw Cartesian tensor (atomic units):'
        before, sep, after = text.rpartition(marker)
        last = before.split('POLARIZABILITY TENSOR (Dipole/Dipole)')[-1]
        tag = 'MP2' if 'mp' in key else 'SCF'
        if not sep or not re.search(r'Method\s+:\s+'+tag+r'\s', last):
            raise ValueError(f'{key} unexpected method')
        if tag == 'MP2' and 'Relaxed density' not in last:
            raise ValueError(f'{key} unrelaxed MP2')
        if key[-1] != '0':
            kind = 'imag' if key[-1] == 'i' else 'real'
            if not re.search(kind+r' frequency\s*:\s*0\.080\s', last):
                raise ValueError(f'{key} unexpected frequency')
        tensor = np.array([line.split() for line in after.splitlines()[1:4]], dtype=float)
        if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
            raise ValueError(f'{key} invalid tensor')
        row['alpha_au'] = tensor.tolist()
    return dict(program='ORCA 7.0.0', runs=data)


def compare(data, spin, gpu=False):
    """Compare all entries of each control tensor. Return maximum errors."""
    mf = reference(spin)
    if gpu:
        mf = mf.to_gpu()
    opts = dict(auxbasis=AUX, frozen=1)
    old = mp2_polar.polarizability(mf, **opts)
    t = time.perf_counter()
    r = mp2_dynamic.polarizability(mf, [0., .08, .08j], **opts)
    out = dict(seconds=time.perf_counter()-t, residual=r['residual'])
    for i, suffix in enumerate('0ri'):
        key = f'{spin}hf{suffix}'
        out[key] = abs(r['scf_polarizability'][i]-data['runs'][key]['alpha_au']).max()
    key = f'{spin}mp0'
    out[key] = abs(r['polarizability'][0]-data['runs'][key]['alpha_au']).max()
    out['static'] = abs(r['polarizability'][0]-old['polarizability']).max()
    out['iso'] = r['isotropic'].tolist()
    return out


def solvers(spin, gpu=False):
    """Same orbitals and RI fit. Change only the small-system solver choice."""
    from unittest.mock import patch
    mf = reference(spin)
    opts = dict(auxbasis=AUX, frozen=1, freq=[0., .08, .08j])
    baseline = mp2_dynamic.polarizability(mf, **opts)
    if gpu:
        mf = mf.to_gpu()
    for explicit in (False, True):
        with (patch.object(mp2_dynamic, '_explicit', return_value=explicit),
              patch.object(mp2_dynamic, '_dense_channels', wraps=mp2_dynamic._dense_channels) as dense):
            t = time.perf_counter()
            result = mp2_dynamic.polarizability(mf, **opts)
            dt = time.perf_counter()-t
        keys = ['polarizability', 'corr_polarizability', 'corr_dm']
        error = {key: abs(result[key]-baseline[key]).max() for key in keys}
        yield dict(spin=spin, explicit=explicit, dense_calls=dense.call_count, seconds=dt, error=error,
                   residual=result['residual'])


def periodic(spin=0, basis='sto3g', k=4, step=.003, gpu=False, tensor=False, real=None):
    """Independent periodic finite fields for frozen-core SCS-MP2."""
    mf = reference(spin, basis)
    ref = PeriodicMP2(mf, **SCS)
    v = np.array([.21, .57, -.44])
    v /= np.linalg.norm(v)
    freq = [(.063 if spin else .084) if real is None else real, .128j]
    r = mp2_dynamic.polarizability(mf.to_gpu() if gpu else mf, freq, **SCS)
    for i, w in enumerate(freq):
        a = np.array([r[key][i] for key in ('scf_polarizability', 'corr_polarizability')])
        if not tensor:
            yield w, v @ a @ v, ref.derivative(v, w, step=step, k=k)
            continue
        fd = np.zeros((3, *a.shape))
        for j, axis in enumerate(np.eye(3)):
            fd[:, :, j, j] = ref.derivative(axis, w, step=step, k=k)
            for i, other in enumerate(np.eye(3)[:j]):
                mixed = ref.derivative((axis+other)/np.sqrt(2), w, step=step, k=k)
                mixed -= .5*(fd[:, :, j, j]+fd[:, :, i, i])
                fd[:, :, j, i] = fd[:, :, i, j] = mixed
        yield w, a, fd


def pole_orders(basis='sto3g', gpu=False):
    """First spin-conserving TDHF pole and one- and two-pole coefficients in xx."""
    mf = reference(1, basis)

    def unpack(block):
        aa, ab, bb = (t.reshape(np.prod(t.shape[:2]), -1) for t in block)
        return np.block([[aa, ab], [ab.T, bb]])

    a, b = map(unpack, mf.TDHF().get_ab())
    d = np.linalg.eigvals((a-b) @ (a+b))
    if np.max(abs(d.imag)) > 1.e-10 or np.min(d.real) <= 0:
        raise ValueError('requires a stable TDHF reference')
    pole = np.sqrt(np.min(d.real))
    step = 1.e-4/2**np.arange(4)
    freq = np.r_[pole-step, pole+step]
    r = mp2_dynamic.polarizability(mf.to_gpu() if gpu else mf, freq, frozen=1, auxbasis=AUX)
    lo, hi = np.split(r['scf_polarizability'][:, 0, 0], 2)
    p, q = np.split(r['corr_polarizability'][:, 0, 0], 2)
    return pole, step, (lo-hi)*step/2, (p+q)*step**2/2


def exact_limit(gpu=False, spin=0):
    """Weak-coupling coefficient of the HeH+ singlet or HeH doublet minus TDHF."""
    mol = gto.M(atom='He 0 0 0; H .13 .17 .87', charge=1-spin, spin=spin,
                basis='6-31g', verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol).density_fit(auxbasis=AUX)
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf)
    sub = mf.to_gpu() if gpu else copy.copy(mf)
    xp = np
    if gpu:
        import cupy as xp
    # At lambda = 0 the orbital kernel vanishes. Keep the physical RI
    # interaction in the coefficient of the second-order energy.
    sub.gen_response = lambda *args, **kw: xp.zeros_like
    freq = [0., .08, .2j]
    corr = mp2_dynamic.polarizability(sub, freq, auxbasis=AUX)['corr_polarizability']
    for w, analytic in zip(freq, corr):
        yield w, analytic, weak_coupling(mf, w, AUX)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--decks', type=Path)
    group.add_argument('--extract', type=Path)
    group.add_argument('--exact', action='store_true')
    group.add_argument('--periodic', action='store_true')
    group.add_argument('--poles', action='store_true')
    group.add_argument('--solvers', action='store_true')
    p.add_argument('--tensor', action='store_true')
    p.add_argument('--real', type=float)
    p.add_argument('--spin', type=int, choices=(0, 1))
    p.add_argument('--basis', default='sto3g')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--step', type=float, default=.003)
    args = p.parse_args()
    if args.decks:
        for key, text in inputs():
            folder = args.decks/key
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(text)
    elif args.extract:
        args.data.write_text(json.dumps(extract(args.extract), indent=2)+'\n')
    elif args.exact:
        for spin in ((0, 1) if args.spin is None else (args.spin,)):
            for w, actual, rows in exact_limit(args.gpu, spin):
                print('spin', spin, w, 'max|analytic-FD|', abs(rows-actual).max(axis=(1, 2)))
    elif args.poles:
        pole, h, scf1, mp2 = pole_orders(args.basis, args.gpu)
        print('NH2 TDHF pole', pole, 'h, HF simple pole, MP2 double pole')
        print(np.stack((h, scf1, mp2), axis=1))
    elif args.solvers:
        for spin in ((0, 1) if args.spin is None else (args.spin,)):
            for row in solvers(spin, args.gpu):
                print(json.dumps(row))
    elif args.periodic:
        for spin in ((0, 1) if args.spin is None else (args.spin,)):
            for w, a, rows in periodic(spin, args.basis, args.k, args.step,
                                       args.gpu, args.tensor, args.real):
                if args.tensor:
                    err = abs(a-rows).max(axis=(-2, -1))
                    print('spin', spin, 'z', w, 'max errors, HF and correlation\n', err)
                else:
                    print('spin', spin, 'z', w, 'HF, corr', a, 'analytic-FD\n', a-rows)
    else:
        data = json.loads(args.data.read_text())
        for spin in (0, 1):
            print('spin', spin, json.dumps(compare(data, spin, args.gpu), indent=2))


if __name__ == '__main__':
    main()
