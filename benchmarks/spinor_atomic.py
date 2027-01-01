"""Extrapolate the full Hirshfeld response, preserving genuine integration defects."""
import argparse
import json

from electrolites import atomic_response, spinor_multipole, x2c_spinor
from .atomic_dynamic import DATA
from .atomic_properties import CASES, converge, molecule
from .spinor_raman import maximum


def run(name='water', gpu=False, level=5, axis='static', speed=160.):
    mol = molecule(name)
    mf = converge(mol)
    # An open-shell optical response can amplify the usual SCF tolerance.
    mf.set(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f'failed tight reference for {name}')
    freq = {'static': 0., 'r': .08, 'i': .08j}[axis]
    rhf = atomic_response.analyze(mf, level=level, freq=freq, tol=1.e-12)
    index = [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]
    target = dict(CASES[name])
    if axis != 'static':
        target.update(json.loads(DATA.read_text())[name+'-'+axis])
    ref = dict(charges=rhf['charges'], dipole=rhf['dipole'],
               quadrupole=rhf['quadrupole'][:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
               polarizability=rhf['orca_components'], analytic=rhf['analytic'],
               dq=rhf['charge_response'], dipole_full=rhf['polarizability'],
               mixed=rhf['quadrupole_response'][:, index[1], index[0]])
    rows = []

    def report(speed, values):
        errors = {k: maximum(x-target[k]) for k, x in values.items() if k in target}
        return dict(name=name, gpu=gpu, level=level, axis=axis, c=speed, orca=errors,
                    independent={k: maximum(x-ref[k]) for k, x in values.items()})

    for c in (None, speed, 2.*speed, 4.*speed):
        s = x2c_spinor.solve(mol, light_speed=c, gpu=gpu, conv_tol=1.e-13,
                             conv_tol_grad=5.e-10, dm0=mf.make_rdm1(), max_cycle=200)
        r = spinor_multipole.atomic(s, freq.real, damping=freq.imag, level=level)
        values = {k: r[k] for k in ('charges', 'dipole', 'quadrupole')}
        values.update(polarizability=r['response'][:, index[0], index[1]],
                      analytic=r['analytic'][:3, :3], dq=r['charge_response'][:, :3],
                      dipole_full=r['response'][:, :3, :3], mixed=r['response'][:, 3:, :3])
        result = report(s._system.c, values)
        result.update(residual=float(r['residual']), charge_error=float(r['charge_error']),
                      dipole_error=maximum(r['response_error'][:3, :3]),
                      joint_error=maximum(r['response_error']))
        yield result
        if c:
            rows.append(values)
        del s
    limit = {k: (rows[0][k]-20.*rows[1][k]+64.*rows[2][k])/45. for k in ref}
    yield report('limit', limit)
    yield report('SCF', ref)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--axis', choices=['static', 'r', 'i'], default='static')
    p.add_argument('--speed', type=float, default=160., help='first of three doubled speeds')
    p.add_argument('--level', type=int, default=5)
    p.add_argument('--names', nargs='+', default=['water', 'lif'])
    args = p.parse_args()
    for label in args.names:
        for r in run(label, args.gpu, args.level, args.axis, args.speed):
            print(json.dumps(r), flush=True)
