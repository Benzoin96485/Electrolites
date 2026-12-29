"""ORCA 7 ECP and all-electron MBIS tests with independent density integration.

See docs/M3_MBIS_ECP.md. Reproduce the molecular inputs with --collect
in scratch. All fields and lengths are in atomic units.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from benchmarks import hirshfeld_heavy as heavy


DATA = Path(__file__).with_name('data') / 'mbis_ecp_orca7.json'
TRANSFER = ('n2', 'cl2', 'i2m', 'rbcl', 'srf', 'agoh', 'hi', 'csi', 'baf', 'lao', 'auh', 'hgcl2')
FIELDS = [0., 1e-4, -1e-4, 1e-5, -1e-5, 1e-6, -1e-6, 1e-7, -1e-7]
AXES = dict(dipole='x y z', quadrupole='xx yy zz xy xz yz',
            octupole='xxx yyy zzz xxy xxz xyy xyz xzz yyz yzz')


def cases():
    for field in FIELDS:
        yield f'field/{field}', 'i2m', 7.5, '1e-12', field
    for name in ('n2', 'cl2'):
        for field in FIELDS[:5]:
            yield f'field/{field}', name, 7.5, '1e-12', field
    for name in heavy.SYSTEMS:
        yield 'base', name, 7.5, '1e-8', 0.
    for name in ('rbcl', 'hi', 'auh', 'srf', 'agoh', 'i2m', 'baf', 'hi-ae'):
        yield 'acc/6.5', name, 6.5, '1e-8', 0.
    for name in ('baf-tight', 'srf-tight', 'lao-tight', 'rbcl', 'hi', 'auh', 'i2m'):
        for acc in (5., 9., 12.):
            yield f'acc/{acc}', name, acc, '1e-8', 0.
    for name in ('hi', 'hi-ae', 'baf-tight', 'srf-tight', 'auh', 'rbcl'):
        yield 'strict', name, 7.5, '1e-12', 0.
    for threshold in ('1e-10', '1e-12'):
        for name, acc in (('baf', 6.5), ('lao-tight', 5.), ('lao-tight', 9.)):
            yield f'cut/{threshold}/{acc}', name, acc, threshold, 0.
    for xc in ('PBE', 'PBE0'):
        for name in TRANSFER:
            yield xc, name, 7.5, '1e-8', 0.
        for name in ('baf', 'lao'):
            yield f'stab/{xc}', name, 7.5, '1e-8', 0.
        for acc in (5., 9., 12.):
            yield f'grid/{acc}/{xc}', 'hgcl2', acc, '1e-8', 0.


def deck(name, acc, threshold, field, group=None):
    inp = heavy.deck(name, acc).replace('Hirshfeld', 'Hirshfeld MBIS')
    xc = (group or '').rsplit('/', 1)[-1]
    if xc in ('PBE', 'PBE0'):
        inp = inp.replace('HF def2-SVP', f'KS {xc} def2-SVP')
        if group.startswith('stab/'):
            inp = inp.replace('NoSym Bohrs', 'NoSym Bohrs Stab')
    control = f'IntAcc {acc} MBIS_CHARGETHRESH {threshold} MBIS_LARGEPRINT true'
    inp = inp.replace(f'IntAcc {acc}', control)
    if field:
        inp = inp.replace('%scf ', f'%scf EField 0,0,{field:.9f} EFieldOrigin 0,0,0 ')
    return inp


def _table(block, tag, n, size):
    """ORCA property arrays print in panels of up to eight columns."""
    lines = iter(block.split('&'+tag+' ')[1].splitlines()[1:])
    result = np.zeros((n, size))
    first = 0
    while first < size:
        cols = [int(x) for x in next(lines).split()]
        if not cols or cols != list(range(first, first+len(cols))):
            raise ValueError(f'invalid {tag} columns')
        if next(lines).strip():
            raise ValueError(f'malformed {tag} array')
        for i in range(n):
            row = next(lines).split()
            if int(row[0]) != i or len(row) != len(cols)+1:
                raise ValueError(f'invalid {tag} row')
            result[i, cols] = [float(v) for v in row[1:]]
        first += len(cols)
    if not np.isfinite(result).all():
        raise ValueError(f'nonfinite {tag} array')
    return result[:, 0] if size == 1 else result


def read(folder, name):
    """Check termination, charge sums and the electron trace of the MOs."""
    h = heavy.read(folder, name)
    mol = heavy.molecule(name)
    block = (folder/name/'calc.property.txt').read_text().rsplit(
        '$SCF_MBIS_Population_Analysis', 1)[1].split('$End')[0]

    def scalar(tag):
        return block.split('&'+tag+' ')[1].splitlines()[0].split(']')[1].split()[0]

    data = {}
    for key, tag in [('charges', 'AtomicCharges'), ('spin', 'AtomicSpin'),
                     ('valence_population', 'NPOPVAL'), ('valence_width', 'SIGMAVAL'),
                     ('radial3', 'ThirdRadialMoment')]:
        data[key] = _table(block, tag, mol.natm, 1).tolist()
    for key, labels in AXES.items():
        data[key] = _table(block, 'Atomic'+key.title(), mol.natm, len(labels.split())).tolist()
    alpha, beta = float(scalar('DENSA')), float(scalar('DENSB'))
    np.testing.assert_allclose([mol.atom_charges().sum()-sum(data['charges']), sum(data['spin'])],
                               [alpha+beta, alpha-beta], atol=5e-9, rtol=0.)
    dm = heavy.same_density(folder, name)
    trace = np.einsum('...ij,ij->...', dm, mol.intor_symmetric('int1e_ovlp'))
    np.testing.assert_allclose(trace, mol.nelec if mol.spin else mol.nelectron, rtol=0., atol=2e-6)
    return dict(energy=h['energy'], hirshfeld_charges=h['charges'], hirshfeld_spin=h['spin'],
                iterations=int(scalar('Niter')), threshold=float(scalar('Thresh')),
                electron_error=alpha+beta-mol.nelectron, spin_error=alpha-beta-mol.spin, **data)


def collect(root, exe=None, workers=1):
    def one(task):
        group, name, *params = task
        folder = root / group
        inp = deck(name, *params, group=group)
        if exe:
            heavy.run(folder, exe, name, inp=inp)
        if (folder/name/'calc.inp').read_text() != inp:
            raise ValueError(f'input mismatch in {folder/name}')
        row = read(folder, name)
        if group.startswith('stab/'):
            text = (folder/name/'calc.out').read_text()
            eig = text.split('lowest eigenvalue of the stability matrix of ')[1].split()[0]
            row['stability'] = float(eig)
        return row

    archive = dict(version='ORCA 7.0.0', axes=AXES, units='atomic', cases={})
    with ThreadPoolExecutor(workers) as pool:
        for (group, name, *_), data in zip(cases(), pool.map(one, cases())):
            archive['cases'].setdefault(group, {})[name] = data
    return archive


def evaluate(name, level, *, folder=None, gpu=False, tol=1e-8, group='base'):
    from pyscf import dft, scf
    from benchmarks.population_analysis import converge
    from electrolites import stockholder

    mol = heavy.molecule(name)
    if folder:
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
        dm = heavy.same_density(folder, name)
    else:
        if group in ('PBE', 'PBE0'):
            mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=group)
            mf.grids.level = 5
            mf.run(conv_tol=1e-12, conv_tol_grad=2e-7, max_cycle=160, diis_space=14,
                   direct_scf=False)
            if not mf.converged:
                raise RuntimeError(f'{group} SCF did not converge for {name}')
        elif name.endswith('-tight'):
            mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, direct_scf=False,
                                  max_cycle=160, diis_space=14)
            if not mf.converged:
                raise RuntimeError(f'SCF did not converge for {name}')
        else:
            mf = converge(mol)
        dm = mf.make_rdm1()
    if gpu:
        import cupy
        dm = cupy.asarray(dm)
    parts = stockholder.analyze(mf, dm=dm, level=level, tol=tol, max_cycle=5000)
    x = parts['mbis']
    out = dict(name=name, level=level, backend=x['backend'], density='ORCA' if folder else 'PySCF',
               iterations=x['iterations'], change=x['change'], objective=x['mbis_objective'],
               electron_error=x['electron_error'], spin_error=x['spin_error'])
    out.update(start=x['mbis_start'], scores=x['trial_objectives'], cycles=x['trial_iterations'])
    for tag in ('charges', 'spin'):
        out['hirshfeld_'+tag] = parts['hirshfeld'][tag].tolist()
    if not folder:
        out['energy'] = mf.e_tot
    for tag in ('charges', 'spin', 'valence_population', 'valence_width', 'radial3',
                'shell_population', 'shell_width', 'shell_split_curvature',
                'valence_coalesced', 'valence_group_population'):
        out[tag] = x[tag].tolist()
    for key, labels in AXES.items():
        out[key] = np.stack([x[key][(slice(None), *map('xyz'.index, label))]
                             for label in labels.split()], axis=1).tolist()
    return out


def compare(x, ref):
    errors = {}
    for key in ('charges', 'spin', 'valence_population', 'valence_width', 'radial3', *AXES,
                'hirshfeld_charges', 'hirshfeld_spin'):
        actual = np.asarray(x[key])
        expected = np.asarray(ref[key])
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f'invalid {key} for {x["name"]}')
        errors[key] = float(abs(actual-expected).max())
    return errors


def density_distance(root, group, name):
    """Frobenius distance in the orthonormalized AO basis."""
    a = heavy.same_density(root/group, name)
    base = group.rsplit('/', 1)[-1] if group.startswith(('stab/', 'grid/')) else 'base'
    b = heavy.same_density(root/base, name)
    overlap = heavy.molecule(name).intor_symmetric('int1e_ovlp')
    chol = np.linalg.cholesky(overlap)
    return float(np.linalg.norm(chol.T @ (a-b) @ chol))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--collect', type=Path, help='check and archive all reference outputs')
    source.add_argument('--fixed', type=Path, help='replay on the exported orbitals')
    p.add_argument('--orca', type=Path, help='also generate missing inputs and orbitals for --collect')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--level', type=int, default=5)
    p.add_argument('--tol', type=float, default=1e-8)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--name', choices=heavy.SYSTEMS, nargs='+')
    p.add_argument('--group', help='e.g. base, acc/6.5 or field/0.0')
    p.add_argument('--report', type=Path, help='write full predictions including fitted shells')
    args = p.parse_args()
    if args.collect:
        if args.name or args.group:
            p.error('--collect always archives the complete set')
        data = collect(args.collect, args.orca.resolve() if args.orca else None, args.workers)
        args.data.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        return
    if args.orca:
        p.error('--orca needs --collect')
    records = json.loads(args.data.read_text())['cases']
    rows = []
    for group, name, *_ in cases():
        if not args.fixed and group not in ('base', 'PBE', 'PBE0'):
            continue
        if (args.name and name not in args.name) or (args.group and group != args.group):
            continue
        ref = records[group][name]
        x = evaluate(name, args.level, folder=args.fixed/group if args.fixed else None,
                     gpu=args.gpu, tol=args.tol, group=group)
        x.update(group=group, errors=compare(x, ref))
        if args.fixed:
            if group not in ('PBE', 'PBE0'):
                x['density_distance'] = density_distance(args.fixed, group, name)
        else:
            x['energy_error'] = x['energy']-ref['energy']
        print(group, name, x['iterations'], ref['iterations'], json.dumps(x['errors']), flush=True)
        rows.append(x)
    if not rows:
        p.error('no matching cases, use --fixed for field and integration controls')
    if args.report:
        args.report.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
