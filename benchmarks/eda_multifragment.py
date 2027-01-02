"""Native metal EDA controls and independent three- and four-body audits."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.eda_dh import LABELS, number
from benchmarks import eda_spin_endpoint as spin

ARCHIVE = Path(__file__).with_name('data')/'eda_multifragment_orca7.json'
STUDY = ('gd', 'mn', 'cu')
REFINE = ('aqua', 'linear', 'bent', 'three', 'gd', 'mn', 'au', 'yb')


@dataclass(frozen=True)
class Complex:
    metal: str
    charge: int
    spin: int
    ligands: tuple

    @property
    def geometry(self):
        return (self.metal+' 0 0 0', *self.ligands)

    def partition(self, separate):
        atoms = []
        count = 0
        for group in self.geometry:
            n = group.count(';')+1
            atoms.append(list(range(count, count+n)))
            count += n
        return atoms if separate else [[0], list(range(1, count))]


def co(d):
    return f'C 0 0 {d}; O 0 0 {d+1.14}'


def water(d):
    return f'O 0 0 {d}; H .75695 0 {d+.58588}; H -.75695 0 {d+.58588}'


def linear(d):
    z = -d-1.14
    return (co(d), f'O 0 0 {z}; C 0 0 {z+1.14}')


SYSTEMS = {
    'cu': Complex('Cu', 1, 0, (co(1.89),)),
    'zn': Complex('Zn', 2, 0, (water(2.04),)),
    'mn': Complex('Mn', 2, 5, (water(2.26),)),
    'ag': Complex('Ag', 1, 0, (co(2.10),)),
    'au': Complex('Au', 1, 0, (co(1.95),)),
    'yb': Complex('Yb', 2, 0, (water(2.42),)),
    'gd': Complex('Gd', 3, 7, (water(2.47),)),
    'la': Complex('La', 3, 0, (water(2.50),)),
    'linear': Complex('Cu', 1, 0, linear(1.92)),
    'bent': Complex('Ag', 1, 0, (co(2.08), 'C .36 0 -2.08; O .55 0 -3.21')),
    'aqua': Complex('Zn', 2, 0, (water(2.11), 'O 0 0 -2.11; H 0 .75695 -2.69588; H 0 -.75695 -2.69588')),
    'three': Complex('Li', 1, 0, (co(2.08), 'C 1.80 0 -1.04; O 2.79 0 -1.61',
                                  'C -1.80 0 -1.04; O -2.79 0 -1.61')),
}


RSC = {'Gd', 'Yb'}


def rsc_input(element):
    if element not in RSC:
        return ''
    ang = 'spdfghi'
    basis = gto.basis.load('stuttgart_rsc', element)
    ncore, shells = gto.basis.load_ecp('stuttgart_rsc', element)
    text = f'%basis\n NewGTO {element}\n'
    for l, *rows in basis:
        for j in range(1, len(rows[0])):
            primitives = [(row[0], row[j]) for row in rows if row[j]]
            text += f' {ang[l]} {len(primitives)}\n'
            for i, (ex, coeff) in enumerate(primitives, 1):
                text += f' {i} {ex:.14g} {coeff:.14g}\n'
    # Stuttgart RSC here includes a zero local potential. The highest
    # nonlocal projection is g, so the zero local shell is h.
    assert ncore == 28 and [l for l, _ in shells] == [-1, 0, 1, 2, 3, 4]
    assert not any(shells[0][1])
    text += f' end\n NewECP {element}\n N_core {ncore}\n lmax h\n'
    for l, block in shells[1:]:
        terms = [(ex, c, p) for p, lst in enumerate(block) for ex, c in lst]
        text += f' {ang[l]} {len(terms)}\n'
        for i, (ex, c, power) in enumerate(terms, 1):
            text += f' {i} {ex:.14g} {c:.14g} {power}\n'
    return text+' h 1\n 1 1.0 0.0 2\n end\nend\n'


def inputs(name, xc, cp, separate=False, rule='simpson', refine=False):
    cp = bool(cp)
    system = SYSTEMS[name]
    fragments = system.partition(separate)
    method = f'{xc} NoRI NoCOSX def2-SVP DefGrid3 VeryTightSCF NoAutoStart NoSym'
    basis = rsc_input(system.metal)
    if refine is True or refine == 'scf':
        method = method.replace('VeryTightSCF', 'ExtremeSCF')
        basis += '%scf Thresh 1e-14 TCut 1e-15 end\n'
    if xc != 'HF' and (refine is True or refine == 'grid'):
        basis += '%method GridPruning Unpruned AngularGrid 7 IntAcc 10 end\n'
    text = f'! {method} EDA\n%maxcore 2300\n{basis}%eda\n'
    if rule != 'simpson':
        index = {'midpoint': 0, 'boole': 2}[rule]
        text += f' Orbital_Approx {index}\n'
    for i in range(len(fragments)):
        text += f' Frag{i+1}_MethodFile "frag.method"\n'
        text += (f' Frag{i+1}_C {0 if i else system.charge}\n'
                 f' Frag{i+1}_M {1 if i else 1+system.spin}\n')
    text += f' BSSE {cp}\nend\n* xyz {system.charge} {system.spin+1}\n'
    coords = '; '.join(system.geometry).split('; ')
    for i, group in enumerate(fragments):
        for atom in group:
            s, pos = coords[atom].split(maxsplit=1)
            text += f'{s}({i+1}) {pos}\n'
    return {'calc.inp': text+'*\n', 'frag.method': method+'\n'+basis}


def write(folder, names=SYSTEMS):
    for name in names:
        s = SYSTEMS[name]
        for xc in ('HF', 'PBE0'):
            for cp in [False, True]:
                out = folder/f'{name}-{xc}-{int(cp)}'
                out.mkdir(parents=True)
                for f, t in inputs(name, xc, cp).items():
                    (out/f).write_text(t)
        if len(s.ligands) > 1:
            out = folder/f'{name}-explicit'
            out.mkdir(parents=True)
            for f, t in inputs(name, 'HF', True, True).items():
                (out/f).write_text(t)


def controls(folder, names=STUDY):
    for name in names:
        for xc in ('HF', 'PBE0'):
            for cp in (False, True):
                for rule in ('midpoint', 'boole'):
                    out = folder/f'{name}-{xc}-{int(cp)}-{rule}'
                    out.mkdir(parents=True)
                    for f, t in inputs(name, xc, cp, rule=rule).items():
                        (out/f).write_text(t)


def refined(folder):
    for name in REFINE:
        xc = 'HF' if name in ('au', 'yb') else 'PBE0'
        for cp in (False, True):
            out = folder/f'{name}-{xc}-{int(cp)}'
            out.mkdir(parents=True)
            for f, t in inputs(name, xc, cp, refine=True).items():
                (out/f).write_text(t)


def factors(folder):
    for name in ('aqua', 'linear'):
        for cp in (False, True):
            for change in ('scf', 'grid'):
                out = folder/f'{name}-PBE0-{int(cp)}-{change}'
                out.mkdir(parents=True)
                for f, t in inputs(name, 'PBE0', cp, refine=change).items():
                    (out/f).write_text(t)


def molecule(name):
    s = SYSTEMS[name]
    basis = {s.metal: 'stuttgart_rsc', 'default': 'def2-svp'} if s.metal in RSC else 'def2-svp'
    ecp = {}
    if s.metal in RSC or gto.charge(s.metal) > 36:
        ecp = {s.metal: 'stuttgart_rsc' if s.metal in RSC else 'def2-svp'}
    return gto.M(atom='; '.join(s.geometry), basis=basis, ecp=ecp,
                 spin=s.spin, charge=s.charge, verbose=0, parse_arg=False)


def mean_field(name, xc, *, gpu=False, grid=4, angular='default'):
    m = molecule(name)
    if xc == 'HF':
        mf = (scf.UHF if m.spin else scf.RHF)(m)
    else:
        mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        mf.grids.level = grid
    if gpu:
        mf = mf.to_gpu()
    if xc != 'HF' and angular != 'default':
        from electrolites.eda_nocv import refine_grid
        ids = {'center': [0], 'ligands': range(1, m.natm), 'full': range(m.natm)}
        refine_grid(mf, [m.atom_symbol(i) for i in ids[angular]])
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 5.e-8
    mf.max_cycle = 110
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'no reference SCF for {name} {xc}')
    return mf


def native(path, name, xc, cp, rule='simpson', refine=False):
    for file, text in inputs(name, xc, cp, rule=rule, refine=refine).items():
        if (path/file).read_text() != text:
            raise ValueError(f'{path}: different input')
    out = (path/'calc.out').read_text()
    if ((path/'status').read_text().strip() != '0' or
            'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out):
        raise ValueError(f'{path}: failed calculation')
    table = out.split('Energy Decomposition Analysis\n')[-1]
    values = {k: number(table, label) for k, label in LABELS.items() if k != 'mp2'}
    energies = [number(table, k) for k in ('Adduct', 'Fragment 1', 'Fragment 2')]
    pairs = {}
    for block in re.split(r'\n +NOCV analysis *', table)[1:]:
        key = block.splitlines()[0].strip().lower() or 'total'
        raw = [list(map(float, line.split())) for line in block.split('Sum_k')[0].splitlines()
               if re.match(r'^\s+-\d+\.', line)]
        if (not raw or any(len(row) != 5 or abs(row[0]+row[1]) > 2.e-7 for row in raw)
                or key in pairs):
            raise ValueError('invalid NOCV table')
        pairs[key] = [r[1:4] for r in raw]
    if (set(pairs) != ({'alpha', 'beta'} if SYSTEMS[name].spin else {'total'})
            or abs(values['interaction']-energies[0]+sum(energies[1:])) > 3.e-9):
        raise ValueError(f'{path}: inconsistent native result')
    return dict(terms=values, energies=energies, pairs=pairs)


def calculation(mf, name, cp, separate):
    from electrolites.eda_nocv import eda
    s = SYSTEMS[name]
    frags = s.partition(separate)
    charges = [s.charge]+[0]*(len(frags)-1)
    spins = [s.spin]+[0]*(len(frags)-1)
    return eda(mf, frags, charges=charges, spins=spins, counterpoise=cp,
               conv_tol=1.e-11)


def differences(res, ref):
    from electrolites.eda_nocv import HARTREE2KCAL
    errors = {k: res[k]-v for k, v in ref['terms'].items()}
    for key, rows in ref['pairs'].items():
        ours = res['nocv'][key]
        size = len(ours['energies'])
        n = min(len(rows), size)
        errors[key+'_size'] = [len(rows), size]
        errors[key+'_tail'] = max([0.] + [r[0] for r in rows[n:]] + list(ours['eigenvalues'][n:]))
        for i, field in enumerate(('eigenvalues', 'energies', 'kinetic')):
            scale = 1. if i == 0 else HARTREE2KCAL
            raw = np.array(rows)[:n]
            diff = scale*ours[field][:n]-raw[:, i]
            errors[key+'_'+field] = abs(diff).max(initial=0.)
            if i:
                # Aggregating close lines is more informative than comparing
                # individual orbitals in a symmetry-related pair.
                from electrolites.eda_channels import _ranges
                errors[key+'_'+field+'_groups'] = max(
                    (abs(diff[first:last].sum()) for first, last in _ranges(raw[:, 0], 1.e-4)
                     if raw[last-1, 0] >= 1.e-4), default=0.)
    return errors


def populations(res):
    """Independently diagonalize a deformation density in orthogonal AOs."""
    from electrolites._population import host
    from electrolites.eda_channels import analyze, subspace_density

    mol = res['mol']
    matrix = mol.intor_symmetric('int1e_ovlp')
    w, u = np.linalg.eigh(matrix)
    root = (u*np.sqrt(w)) @ u.T
    slices = mol.aoslice_by_atom()
    parts = [np.concatenate([np.arange(*slices[i, 2:]) for i in p['atoms']])
             for p in res['fragments']]
    d = host(res['dm_adduct']-res['dm_orthogonal'])
    checks = dict(eigen=0., trace=0., matrix=0., projection=0., energy=0.)
    delta = {}
    for kind in ('lowdin', 'mulliken'):
        result = analyze(res, method=kind, degeneracy_tol=1.e-5)
        checks['trace'] = max(checks['trace'], abs(result.charges.sum()-mol.charge))
        delta[kind] = result.gain.tolist()
        energy = 0.
        for key, channel in result.channels.items():
            dd = d.sum(0) if key == 'total' else d[0 if key == 'alpha' else 1]
            eig, orbitals = np.linalg.eigh(root @ dd @ root)
            positive = orbitals[:, ::-1]
            block = np.zeros_like(matrix)
            for group in channel.groups:
                i = list(group.indices)
                occ = group.occupations
                checks['eigen'] = max(checks['eigen'], abs(eig[::-1][i]-occ).max(),
                                      abs(eig[i]+occ).max())
                if kind == 'lowdin':
                    for vectors, value in ((positive, group.accumulation),
                                           (orbitals, group.depletion)):
                        diag = vectors[:, i]**2 @ occ
                        independent = np.array([diag[atoms].sum() for atoms in parts])
                        checks['projection'] = max(checks['projection'],
                                                   abs(value-independent).max())
                block += host(subspace_density(res, group))
                energy += group.energy
                checks['trace'] = max(checks['trace'], abs(group.change.sum()))
            checks['matrix'] = max(checks['matrix'], abs(root @ (block-dd) @ root).max())
            diag = np.diag(root @ dd @ root if kind == 'lowdin' else dd @ matrix)
            checks['projection'] = max(checks['projection'], abs(
                channel.orbital-[diag[idx].sum() for idx in parts]).max())
        checks['energy'] = max(checks['energy'], abs(
            energy+res['pair_residual']-res['orbital_ts']))
    return dict(checks=checks, gain=delta)


def audit(name, xc, *, gpu=False, grid=4, records=None, tighter=None, angular='default'):
    mf = mean_field(name, xc, gpu=gpu, grid=grid, angular=angular)
    multi = len(SYSTEMS[name].ligands) > 1
    for cp in (False, True):
        key = f'{name}-{xc}-{int(cp)}'
        grouped = calculation(mf, name, cp, False)
        row = dict(name=key, interaction=grouped['interaction'], **populations(grouped))
        if records is not None:
            ref = records[key]
            row['errors'] = differences(grouped, ref)
            if tighter and key in tighter:
                row['refined'] = differences(grouped, tighter[key])
        if multi:
            split = calculation(mf, name, cp, True)
            diff = grouped['fragments'][1]['energy'] - sum(
                f['energy'] for f in split['fragments'][1:])
            row['split'] = dict(interaction=split['interaction'], ligands=diff,
                                closure=split['interaction']-grouped['interaction']-diff,
                                **populations(split))
        yield row


def write_all(folder):
    write(folder/'cases')
    controls(folder/'rules')
    refined(folder/'refine')
    factors(folder/'factors')
    spin.nh2_inputs(folder/'nh2')


def extract(folder, exporter=None):
    data, rejected, models, tighter = {}, [], {}, {}
    for name, system in SYSTEMS.items():
        if len(system.ligands) > 1:
            path = folder/'cases'/(name+'-explicit')
            out = (path/'calc.out').read_text()
            for f, s in inputs(name, 'HF', True, True).items():
                if (path/f).read_text() != s:
                    raise ValueError(f'{path}: changed negative control')
            if ((path/'status').read_text().strip() != '11'
                    or 'Unknown identifier in EDA block' not in out
                    or 'Last token : FRAG3_METHODFILE' not in out):
                raise ValueError(f'{path}: changed native parser result')
            rejected.append(name)
        for xc in ('HF', 'PBE0'):
            for cp in (False, True):
                key = f'{name}-{xc}-{int(cp)}'
                path = folder/'cases'/key
                data[key] = native(path, name, xc, cp)
                for setting in variants(name, xc):
                    k = key if setting is True else key+'-'+setting
                    job = folder/('refine' if setting is True else 'factors')/k
                    tighter[k] = native(job, name, xc, cp, refine=setting)
                if name not in STUDY:
                    continue
                models[key] = {}
                for method in spin.WEIGHT:
                    k = key
                    job = path
                    if method != 'simpson':
                        k += '-'+method
                        job = folder/'rules'/k
                        data[k] = native(job, name, xc, cp, method)
                    if exporter:
                        spin.export(job, exporter)
                    models[key][method] = spin.endpoint(job, cp)
    result = dict(program='ORCA 7.0.0', cases=data, refined=tighter, projections=models,
                  rejected=rejected, nh2=spin.nh2(folder/'nh2', exporter))
    check(result)
    return result


def variants(name, xc):
    if name not in REFINE or (xc == 'HF') != (name in ('au', 'yb')):
        return ()
    return (True, 'scf', 'grid') if name in ('aqua', 'linear') else (True,)


def check(doc):
    """Recompute all scalar diagnostics from the compact records."""
    if doc['program'] != 'ORCA 7.0.0':
        raise ValueError('unexpected version')
    if set(doc['rejected']) != {n for n, s in SYSTEMS.items() if len(s.ligands) > 1}:
        raise ValueError('missing explicit negative control')
    data, models = doc['cases'], doc['projections']
    required, switches = set(), set()
    rows = {}
    for n in SYSTEMS:
        for xc in ('HF', 'PBE0'):
            for cp in (0, 1):
                key = f'{n}-{xc}-{cp}'
                required.add(key)
                for setting in variants(n, xc):
                    switches.add(key if setting is True else key+'-'+setting)
                if n not in STUDY:
                    continue
                weights = {'simpson': data[key]}
                for r in ('midpoint', 'boole'):
                    required.add(key+'-'+r)
                    weights[r] = data[key+'-'+r]
                rows[key] = spin.compare(weights, models[key], xc)
    if (set(data) != required or set(models) != set(rows) or set(doc['refined']) != switches or
            set(doc['nh2']) != {s+p for p in spin.previous.OPEN for s in ('hf-', '')}):
        raise ValueError('unexpected study controls')
    for k, v in list(data.items())+list(doc['refined'].items()):
        terms = v['terms']
        e, x, y = v['energies']
        if (not np.isfinite([*terms.values(), e, x, y]).all()
                or set(terms) != set(LABELS)-{'mp2'}
                or abs(terms['interaction']-e+x+y) > 3.e-9):
            raise ValueError(f'inconsistent energy record {k}')
        if set(v['pairs']) != ({'alpha', 'beta'} if SYSTEMS[k.split('-')[0]].spin else {'total'}):
            raise ValueError(f'unexpected channels {k}')
        for channel in v['pairs'].values():
            p = np.asarray(channel)
            if (not len(p) or p.shape != (len(p), 3) or not np.isfinite(p).all()
                    or (np.diff(p[:, 0]) > 1.e-8).any() or p[:, 0].min() < 0.):
                raise ValueError(f'inconsistent native pairs {k}')
    for k, v in doc['nh2'].items():
        if (not np.isfinite(list(v.values())).all()
                or abs(v['reported']-v['direct']-v['gap']) > 1.e-13
                or abs(v['gap']-v['model']-v['residual']) > 1.e-13):
            raise ValueError(f'inconsistent NH2 control {k}')
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--write', type=Path)
    p.add_argument('--folder', type=Path)
    p.add_argument('--exporter', type=Path)
    p.add_argument('--archive', type=Path)
    p.add_argument('--endpoints', action='store_true')
    p.add_argument('--sensitivity', action='store_true')
    p.add_argument('--case', choices=list(SYSTEMS), nargs='+')
    p.add_argument('--xc', choices=['HF', 'PBE0'], nargs='+', default=['HF', 'PBE0'])
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--grid', type=int, default=4)
    p.add_argument('--angular', choices=['default', 'center', 'ligands', 'full'],
                   default='default', help='disable angular pruning on selected elements')
    args = p.parse_args()
    if args.write:
        return write_all(args.write)
    if (args.archive or args.exporter) and not args.folder:
        p.error('rebuilding or exporting requires --folder')
    doc = extract(args.folder, args.exporter) if args.folder else json.loads(ARCHIVE.read_text())
    diagnostics = check(doc)
    if args.archive:
        args.archive.write_text(json.dumps(doc, sort_keys=True, allow_nan=False,
                                           separators=(',', ':'))+'\n')
        return
    if args.sensitivity:
        for key, case in doc['refined'].items():
            base = '-'.join(key.split('-')[:3])
            ref = doc['cases'][base]
            changes = {k: v-ref['terms'][k] for k, v in case['terms'].items()}
            print(json.dumps(dict(name=key, changes=changes), allow_nan=False))
        return
    if args.endpoints:
        for k, data in {**diagnostics, **doc['nh2']}.items():
            print(json.dumps(dict(name=k, values=data), allow_nan=False))
        return
    for name in args.case or SYSTEMS:
        for xc in args.xc:
            for row in audit(name, xc, gpu=args.gpu, grid=args.grid, records=doc['cases'],
                             tighter=doc['refined'], angular=args.angular):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
