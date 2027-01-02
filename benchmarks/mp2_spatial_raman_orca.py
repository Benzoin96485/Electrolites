"""Mixed nuclear and field differences of relaxed native MP2 plane populations."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import mp2_density_motion_orca as study
from .mp2_density_motion import _weights

DATA = Path(__file__).with_name('data')/'mp2_spatial_raman_orca7.json'


def steps():
    for a in (-8, -4, -2, 2, 4, 8):
        for k in range(-6, 7, 2):
            yield f'm{a}f', k


def geometry(key, kind, k):
    return study.geometry(key, 'motion', int(kind[1:-1]), field=k)


OPTIONS = dict(stencil=steps, make_input=geometry)


def difference(records, order, scale, correlation_only, *, spacing=study.H):
    """Seven field strengths at each of four geometries."""
    w = _weights(3, order)/(2*spacing['field'])**order

    def induced(i):
        def sample(k):
            row = records[f'm{i}f{k}']
            p = np.array(row['pmp2re'])
            return p-row['scfp'] if correlation_only else p

        p0 = sample(0)
        return w @ np.array([sample(k)-p0 for k in range(-6, 7, 2)])

    h = scale*spacing['motion']
    return (induced(-2*scale)-8*induced(-scale)+8*induced(scale)-induced(2*scale))/(12*h)


def compare(key, records, gpu=False, correlation_only=False, *, make_input=geometry,
            solver=None, auxbasis=None, c_os=1., c_ss=1., make_system=study.system,
            spacing=study.H):
    from electrolites import mp2_spatial_raman as mr

    from .mp2_vcd import solve
    from .spinor_raman import maximum

    study.validate(records, key, stencil=steps, make_input=make_input)
    mol, frozen, v = make_system(key)
    mf = (solver or solve)(mol)
    if gpu:
        mf = mf.to_gpu()
    r = mr.kernel(mf, study.Z, v, order=2, polarization=study.FIELD,
                  frozen=frozen, auxbasis=auxbasis, correlation_only=correlation_only, bond=(0, 1),
                  c_os=c_os, c_ss=c_ss)
    stats = dict(key=key, gpu=gpu, correlation_only=correlation_only,
                 residual=r.first.residual)
    for degree, name in enumerate(('first', 'second'), 1):
        response = getattr(r, name)
        x = study.project(response.derivative, response.dipole)[0]
        a, b = [difference(records, degree, scale, correlation_only, spacing=spacing)
                for scale in (2, 4)]
        stats[name] = dict(small=maximum(x-a), large=maximum(x-b),
                           charge=maximum(x[:3]-b[:3]), density=maximum(x[3:6]-b[3:6]),
                           moment=float(abs(x[6]-b[6])), scale=maximum(x),
                           step=maximum(a-b), trace=maximum(response.derivative.electrons))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--correlation-only', action='store_true')
    parser.add_argument('--case', choices=study.CASES)
    args = parser.parse_args()
    if (args.run or args.save) and not args.folder:
        parser.error('specify a scratch --folder')
    if args.run:
        study.generate(args.folder, args.run.resolve(), args.workers, **OPTIONS)
    if args.folder:
        with ThreadPoolExecutor(args.workers) as pool:
            ops = pool.map(lambda k: study.extract(args.folder, k, **OPTIONS), study.CASES)
            data = dict(zip(study.CASES, ops, strict=True))
        if args.save:
            args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    else:
        data = json.loads(DATA.read_text())
    for name in ([args.case] if args.case else study.CASES):
        print(json.dumps(compare(name, data[name], args.gpu, args.correlation_only),
                         allow_nan=False), flush=True)
