"""Export and replay spin-resolved ORCA 7.0.0 molecular DRACO CEH controls.

Use draco_open_ceh with --molden to populate a fresh folder and with
--molden --moread --stencil for the four displaced systems. Exporting
reads only the ORCA files, without running native CEH.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import draco_compare, draco_open_ceh, draco_orca

REFERENCE = Path(__file__).with_name('data')/'draco_native_orca7.json'
STENCIL = ('nh2', 'nh24', 'ch23', 'waterion')


def export(centers, displaced, output):
    data = dict(program='ORCA 7.0.0', theory='HF/def2-SVP DRACO CEH',
                units='atoms Angstrom, radii bohr, charges e, energies Eh',
                step=.002, cases={})
    for name, definition in draco_open_ceh.cases():
        case = draco_orca.collect(centers, name, definition, None)
        data['cases'][name] = case
        if case['name'] not in STENCIL:
            continue
        mol = draco_compare.molecule(case)
        folder = displaced/name
        central = draco_orca.collect(displaced, name, definition, None)
        if central != case:
            raise ValueError(f'inconsistent ORCA central points for {name}')
        occupied = draco_open_ceh._occupied(folder, mol, None)
        direction = np.random.default_rng(888).normal(size=(mol.natm, 3))
        direction /= np.linalg.norm(direction)
        points = draco_open_ceh.displaced(folder, None, mol, case, direction, occupied,
                                           True, 1, data['step'])
        if min(row['overlap'] for row in points.values()) < .99:
            raise ValueError(f'ORCA changed UHF solution for {name}')
        # Approximate seeds identify the targeted UHF state. Each replay
        # solves the full variational problem in its own reaction field.
        case.update(guess=[np.round(c, 5).tolist() for c in occupied],
                    direction=direction.tolist(), stencil=points)
    output.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')).replace(
        ',"orca', ',\n"orca')+'\n')


def check(case, step, gpu=False):
    """Recompute spin-resolved energy and response against seven ORCA energies."""
    from electrolites import draco_hessian
    from electrolites._population import host

    mol = draco_compare.molecule(case)
    occ = [np.asarray(c) for c in case['guess']]
    dm = np.array([c@c.T for c in occ])
    mf = draco_open_ceh._solve(mol, case, gpu, dm, dict(charges='native-ceh'))
    final = [c[:, w > 0] for c, w in zip(host(mf.mo_coeff), host(mf.mo_occ))]
    overlap = draco_open_ceh._overlap(occ, final, mol.intor('int1e_ovlp'))
    if overlap < .99:
        raise RuntimeError('different UHF solution at the central geometry')
    result = draco_hessian.analyze(mf, order=4)
    data = draco_compare.values(mf, gradient=False)
    diff = draco_compare.compare(mol, case, data)
    diff.update(overlap=float(overlap), evaluations=result['stencil_evaluations'],
                residual=result['response_residual'], check=result['electrostatic_check'])
    u = np.asarray(case['direction'])
    slope = (u*result['gradient']).sum()
    curvature = np.einsum('ax,abxy,by->', u, result['hessian'], u)
    e = {int(k): d['energy']-case['energy'] for k, d in case['stencil'].items()}
    for k in (1, 2):
        d2 = (16.*(e[k]+e[-k])-e[2*k]-e[-2*k])/(12.*(k*step)**2)
        diff[f'gradient{k}'] = slope-draco_open_ceh._slope(e, k, step)
        diff[f'curvature{k}'] = curvature-d2
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', nargs=2, metavar=('CENTERS', 'MOREAD'), type=Path)
    parser.add_argument('--data', type=Path, default=REFERENCE)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.export:
        export(*args.export, args.data)
        return
    data = json.loads(args.data.read_text())
    for name, case in data['cases'].items():
        if 'stencil' in case:
            diff = check(case, data['step'], args.gpu)
            print(json.dumps(dict(name=name, **diff), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
