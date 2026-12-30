"""CO2 Fermi I and H2CO Fermi II mixed vibrational properties (I13).

Run python -m benchmarks.vibrational_resonance co2 h2co [--gpu].
The electronic field and surfaces can be saved independently of the
oscillator contractions with --save DIR and replayed with --read DIR.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from benchmarks.vpt2 import DATA, reference
from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_resonance as vr


def minimum(name, gpu=False):
    """Optimize once on CPU and select the electronic device at the minimum."""
    if name == 'co2':
        mol = gto.M(atom='C 0 0 0; O 0 0 1.16; O 0 0 -1.16', basis='def2-svp', verbose=0)
        mf = an.relax(scf.RHF(mol).run(conv_tol=1e-13))
        if gpu:
            mf = scf.RHF(mf.mol).to_gpu().run(conv_tol=1e-13, direct_scf_tol=1.e-15)
    elif name == 'h2co':
        row = json.loads(DATA.read_text())['pyvpt2']['cases']['h2co']
        eq = an.relax(reference(row), tol=1e-8)
        mf = scf.RHF(eq.mol)
        if gpu:
            mf = mf.to_gpu()
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, direct_scf_tol=1.e-15)
    else:
        raise ValueError(name)
    if gpu:
        import cupy as cp
        assert isinstance(mf.mo_coeff, cp.ndarray)
    print(name, type(mf.mo_coeff), mf.e_tot, mf.mol.atom_coords().tolist(), flush=True)
    return mf


def sample(name, gpu=False, step=.05, extrapolate=False, surface_tol=None):
    """Displaced Hessians and property SCFs on the selected device."""
    mf = minimum(name, gpu)
    kw = dict(step=step, extrapolate=extrapolate)
    ff = an.force_field(mf, pairs='all', **kw)
    if surface_tol is not None:
        mf.conv_tol_grad = an._number(surface_tol, 'surface_tol', np.finfo(float).eps)
        mf.max_cycle = 180
    _, p = va.scf_surfaces(mf, ('efg', 'dipole'), ff=ff, mixed=True, **kw)
    return ff, p


def summarize(name, ff, surfaces, quanta):
    """Report energies, state redistribution, two dipole routes and cut diagnostics."""
    temp = [0., 298.15, 500., 1000.]
    print(name, 'harmonic cm^-1', ff['frequency'], 'ZPE', an.zero_point(ff)['zpe'])
    print('Fermi (modes, gap, coupling) cm^-1')
    for r in an.resonances(ff):
        print(r['modes'], '%12.7f %12.7f' % (r['gap'], r['coupling']))
    tensor, dipole = surfaces['efg'], surfaces['dipole']
    eq = dipole['equilibrium']
    bare = va.dipole(ff, eq)
    # Use carbon Vzz and the molecular-axis dipole (z in CO2, x in H2CO).
    axis = 2 if name == 'co2' else 0
    scalar = {k: v[..., 0, 2, 2] for k, v in tensor.items()}
    print('q     T(K)         Vzz(C)            mu           top         Fermi-cut'
          '     exposed       harm-tail')
    for q in quanta:
        m = vr.Model(ff, quanta=q)
        r = m.average(**tensor, temperature=temp)
        d = m.dipole(eq, temperature=temp)
        sampled = m.average(**dipole, temperature=temp)
        np.testing.assert_allclose(d['value'][0], bare['value'], atol=1e-12, rtol=0)
        for i, t in enumerate(temp):
            print('%d %8.2f %15.10f %15.10f %12.4g %12.4g %12.4g %12.4g' % (
                q, t, r['value'][i, 0, 2, 2], d['value'][i, axis], r['top_population'][i],
                r['incomplete_population'][i], r['exposed_population'][i], r['harmonic_tail'][i]))
        print('  max dipole difference (APT vs displaced SCFs) %.5g' %
              abs(d['value']-sampled['value']).max())
    if not m.resonances:
        raise RuntimeError('no Fermi resonance, check the geometry and the force field')
    k = m.resonances[0]['modes'][2]
    fundamental = m.labels.index(f'v{k}')
    mixed = np.flatnonzero(m.vectors[fundamental]**2 > 1e-6)
    product = m.matrix(**scalar, basis='product')
    print('mixed components of v%d at q=%d' % (k, q))
    print(' cm^-1         weight    Vzz(C) full    diagonals only    mu')
    for idx in mixed:
        c = m.vectors[:, idx]
        v = r['state_value'][idx, 0, 2, 2]
        np.testing.assert_allclose(c @ product @ c, v, atol=1e-12, rtol=0)
        print('%12.6f %10.6f %15.10f %15.10f %15.10f' % (
            m.energy[idx], c[fundamental]**2, v, c**2 @ product.diagonal(),
            d['state_value'][idx, axis]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='+', choices=('co2', 'h2co'))
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float, default=.05)
    parser.add_argument('--extrapolate', action='store_true')
    parser.add_argument('--surface-tol', type=float,
                        help='tighter orbital gradient tolerance at property points only')
    parser.add_argument('--quanta', nargs='+', type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--save', type=Path)
    group.add_argument('--read', type=Path)
    args = parser.parse_args()
    for name in args.case:
        if args.read:
            ff = dict(np.load(args.read/f'{name}field.npz'))
            p = {k: dict(np.load(args.read/f'{name}{k}.npz')) for k in ('efg', 'dipole')}
        else:
            ff, p = sample(name, args.gpu, args.step, args.extrapolate, args.surface_tol)
            if args.save:
                args.save.mkdir(exist_ok=True, parents=True)
                np.savez(args.save/f'{name}field.npz', **ff)
                for k, v in p.items():
                    np.savez(args.save/f'{name}{k}.npz', **v)
        summarize(name, ff, p, args.quanta or range(2, 7 if name == 'co2' else 6))


if __name__ == '__main__':
    main()
