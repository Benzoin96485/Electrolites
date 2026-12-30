"""Compare mixed-level NEARIR fields on the two ORCA benchmark molecules.

python -m benchmarks.nearir_xtb h2o h2co [--gpu] [--xtb /path/to/xtb]
"""
import argparse
import json

import numpy as np

from benchmarks.nearir_xtb_orca import ARCHIVE, MASS, STEPS
from benchmarks.vpt2 import DATA, reference
from electrolites import anharmonic as an
from electrolites import nearir_xtb as nx


def compare(a, b):
    """Maximum absolute changes in the same mode order, accounting for signs."""
    n = len(a['omega'])
    overlap = a['modes'].reshape(n, -1) @ b['modes'].reshape(n, -1).T
    sign = np.sign(np.diag(overlap))
    np.testing.assert_allclose(overlap, np.diag(sign), rtol=0., atol=1.e-5)
    x, y = an.nearir(a), an.nearir(b)
    phase = np.array([sign[i]*sign[j] for i, j in x['modes']])
    return dict(frequency=abs(a['frequency']-b['frequency']).max(),
                cubic=abs(a['cubic_ijj']-b['cubic_ijj']*sign[:, None]).max()*an.CM,
                first=abs(a['dipole1']-b['dipole1']*sign[:, None]).max(),
                second=abs(a['dipole2']-b['dipole2']*np.outer(sign, sign)[..., None]).max(),
                transition=abs(x['moment']-y['moment']*phase[:, None]).max(),
                intensity=abs(x['intensity']-y['intensity']).max())


def report(name, ff, base):
    print(name, ff['displaced_model'], ff['evaluations'], 'xTB calls,',
          ff['gradients'], 'gradients', flush=True)
    print(' '.join(f'{k}={v:.4g}' for k, v in compare(base, ff).items()), flush=True)


def run(case, gpu, xtb):
    data = json.loads(ARCHIVE.read_text())['runs']
    row = json.loads(DATA.read_text())['cases'][case]
    mf = reference(row)
    mass = MASS[case]
    ref = nx.force_field(mf, mass=mass)
    print(case, 'RHF harmonic', ref['frequency'])
    h, p, _ = an.scf_evaluator(mf)(mf.mol.atom_coords())
    args = dict(ref=mf.mol, harmonic=(h, p), mass=mass)
    limit = nx.force_field(**args, stencil='energy', extrapolate=True)
    print('max differences against extrapolated energy stencil h=.1')
    print('frequency, cubic in cm^-1, dipole terms in e bohr, intensity in km/mol')
    for step in (.25, .1, .05, .025):
        for stencil in ('gradient', 'energy'):
            ff = nx.force_field(**args, stencil=stencil, step=step, extrapolate=True)
            print(f'{step:5.3f}  {stencil:8s}', ' '.join(
                f'{k}={v:.4g}' for k, v in compare(limit, ff).items()))
    print('max differences against default tblite at h=.1')
    report('default', ref, ref)
    if xtb:
        ff = nx.force_field(**args, xtb_options={'backend': 'xtb', 'executable': xtb})
        report('standalone', ff, ref)
    if gpu:
        import cupy as cp
        cuda = {'backend': 'native', 'device': 'cuda'}
        cpu = nx.force_field(mf, mass=mass, xtb_options={'backend': 'native'})
        report('native on CPU', cpu, ref)
        only = nx.force_field(mf, mass=mass, xtb_options=cuda)
        report('native xTB on GPU at CPU modes vs native CPU', only, cpu)
        dev = reference(row, gpu=True)
        assert isinstance(dev.mo_coeff, cp.ndarray)
        both = nx.force_field(dev, mass=mass, xtb_options=cuda)
        report('both levels on GPU vs native CPU', both, cpu)
    modes = an.nearir(ref)['modes']
    index = modes.index((0, 2) if case == 'h2o' else (4, 5))
    peak = np.argmax(np.array(data[f'{case}-{min(STEPS)}'])[:, 1])
    print('combination', tuple(i+6 for i in modes[index]),
          'and strongest band at the smallest ORCA step', tuple(i+6 for i in modes[peak]))
    print('h     Tz, I(ORCA)    Tz, I(tblite)    peak I(ORCA) I(tblite)')
    for step in STEPS:
        spec = an.nearir(nx.force_field(**args, step=step))
        native = data[f'{case}-{step}']
        print(f'{step:5.3f} {native[index][-1]: .6f} {native[index][1]:9.2f}',
              f"{spec['moment'][index, 2]: .3g} {spec['intensity'][index]:10.6f}",
              f"{native[peak][1]:12.2f} {spec['intensity'][peak]:10.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='+', choices=MASS)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--xtb', help='optional external xtb executable')
    args = parser.parse_args()
    for case in args.case:
        run(case, args.gpu, args.xtb)


if __name__ == '__main__':
    main()
