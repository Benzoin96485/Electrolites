"""Static RI- and spin-scaled MP2 tensors from ORCA 7 gradients in electric fields."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import mp2_density_motion_orca as study
from . import mp2_hyper_raman_orca as cubic
from . import mp2_ri_motion_orca as ri
from . import mp2_scaled_motion_orca as scaled
from .mp2_raman_orca import extract_field

DATA = Path(__file__).with_name('data')/'mp2_ri_raman_orca7.json'
MODELS = {**scaled.MODELS, 'ri': ('jk', ri.PAIR, 1., 1.)}
CASE = 'water_fc'


def inputs(method):
    def geometry(k=0):
        kind = 'motion' if k else 'base'
        if method == 'ri':
            _, row = ri.geometry(CASE, kind, k, method='jk', study=study)
        else:
            _, row = scaled.geometry(CASE, kind, k, method=method, study=study)
        return row.replace(' SP ', ' EnGrad ')

    initial = geometry()
    yield 'zero', initial
    for k in (-4, -2, 2, 4):
        yield f'motion{k}', geometry(k)
    for index, u in enumerate(cubic.fields()):
        scales = (1., 1.5) if index == 9 else (1.,)
        for scale in scales:
            for k in cubic.NODES:
                f = ','.join(f'{x:.12f}' for x in k*cubic.H*scale*u)
                name = f'field{index}-{k}' if scale == 1. else f'wide-{k}'
                yield name, initial.replace('%scf ', f'%scf EField {f} EFieldOrigin 0,0,0 ')


def runs(root, exe, workers):
    def run(args):
        method, name, expected = args
        path = root/method/name
        inp = path/'calc.inp'
        out = path/'calc.out'
        if exe:
            path.mkdir(parents=True)
            inp.write_text(expected)
            with out.open('w') as stream:
                subprocess.run([str(exe.resolve()), inp.name], cwd=path, timeout=600,
                               check=True, stdout=stream, stderr=subprocess.STDOUT)
        text = out.read_text()
        if (inp.read_text() != expected or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text):
            raise ValueError(f'incorrect ORCA run {path}')
        row = extract_field(path, text, CASE)
        row['residual'] = float(re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', text)[-1])
        props = (path/'calc.property.txt').read_text()
        mu = cubic._property(props, 'MP2_Dipole_Moment', 'dipoleTotal', 1).ravel()
        np.testing.assert_allclose(mu, row['dipole'], rtol=0., atol=5.1e-10)
        return name, dict(row, input=expected, dipole=mu.tolist())

    records = {}
    with ThreadPoolExecutor(workers) as pool:
        for method in MODELS:
            records[method] = dict(pool.map(run, ((method, *item) for item in inputs(method))))
            print('checked', method, len(records[method]), flush=True)
    return records


def compare(data, method, gpu=False):
    from electrolites import mp2_hyper_raman as hr
    from electrolites import mp2_raman as raman

    from .mp2_density_motion import _weights
    from .spinor_raman import maximum

    scf, auxbasis, c_os, c_ss = MODELS[method]
    mol, frozen, v = study.system(CASE)
    expected = dict(inputs(method))
    if expected.keys() != data.keys():
        raise ValueError('incomplete native gradient scan')
    for name, row in data.items():
        if (row['input'] != expected[name] or np.shape(row['gradient']) != (3*mol.natm,)
                or np.shape(row['dipole']) != (3,) or not 0. <= row['residual'] < 1.e-8
                or not np.isfinite([row['energy'], *row['dipole'], *row['gradient']]).all()):
            raise ValueError(f'invalid native record {name}')

    mf = ri.solve(mol, method=scf)
    if gpu:
        mf = mf.to_gpu()
    kw = dict(frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss)
    a = (raman.kernel if auxbasis is None else raman.tensors)(mf, **kw)
    b = hr.tensors(mf, **kw)
    initial = data['zero']
    result = dict(model=method, gpu=gpu, energy=abs(mf.e_tot+a['e_corr']-initial['energy']),
                  dipole=maximum(a['dipole']-initial['dipole']),
                  scf=max(row['residual'] for row in data.values()),
                  residual=max(a['response_residual'], b['response_residual']))
    if 'hessian' in a:
        grad = np.array([data[f'motion{k}']['gradient'] if k else initial['gradient']
                         for k in range(-4, 5, 2)])
        numerical = _weights(2, 1) @ grad/(2*study.H['motion'])
        analytic = np.einsum('ijxy,jy->ix', a['hessian'], v)
        result['hessian'] = maximum(analytic.ravel()-numerical)

    if scf == 'jk':
        from .mp2_ri_gradient_orca import alternative
        probe_a, probe_b = alternative(mf, **kw)

    def sample(prefix, u, step):
        rows = [data[f'{prefix}-{k}'] if k else initial for k in range(-4, 5)]

        def diff(key, degree):
            vals = np.array([row[key] for row in rows])
            return _weights(4, degree) @ (vals-vals[4])/step**degree

        da = np.einsum('...ij,i,j->...', a['derivative'], u, u)
        db = np.einsum('...ijk,i,j,k->...', b['derivative'], u, u, u)
        beta = np.einsum('xij,i,j->x', a['beta'], u, u)
        gamma = np.einsum('xijk,i,j,k->x', b['gamma'], u, u, u)
        value = dict(alpha=maximum(a['alpha'] @ u-diff('dipole', 1)),
                     beta=maximum(beta-diff('dipole', 2)),
                     gamma=maximum(gamma-diff('dipole', 3)),
                     raman=maximum(da.ravel()+diff('gradient', 2)),
                     hyper_raman=maximum(db.ravel()+diff('gradient', 3)))
        if scf == 'jk':
            pa = np.einsum('...ij,i,j->...', probe_a, u, u)
            pb = np.einsum('...ijk,i,j,k->...', probe_b, u, u, u)
            value.update(raman_probe=maximum(pa.ravel()+diff('gradient', 2)),
                         hyper_raman_probe=maximum(pb.ravel()+diff('gradient', 3)))
        return value

    scans = [sample(f'field{i}', u, cubic.H) for i, u in enumerate(cubic.fields())]
    result.update({key: max(scan[key] for scan in scans) for key in scans[0]})
    result['oblique'] = scans[-1]
    result['wide'] = sample('wide', list(cubic.fields())[-1], 1.5*cubic.H)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('specify a scratch --folder')
    if args.folder:
        records = runs(args.folder, args.run, args.workers)
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for method in MODELS:
        print(json.dumps(compare(records[method], method, args.gpu), allow_nan=False), flush=True)
