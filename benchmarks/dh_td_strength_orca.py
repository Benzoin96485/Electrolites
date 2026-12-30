"""Paired ORCA 7 CIS(D) and double-hybrid absorption and ECD controls."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from .cis_d_grad_orca import _array, _scalar
from .dh_td_strength import AUX, build, solve
from electrolites import dh_td_strength
from electrolites._population import host

ARCHIVE = Path(__file__).with_name('data')/'dh_td_strength_orca7.json'
# Unit conversions in *ORCA 7.0.0 output*. Leave the OPS constants untouched.
EV = 27.2113834
CGS = 471.450602
BOHR = .5291772083
VECTORS = ('dipole', 'velocity', 'angular_momentum')
DIPOLE = ('f_length', 'f_velocity', 'R_length', 'R_velocity')
WAVE = ('f_semiclassical', 'R_semiclassical')
HIGHER = ('f_combined_length', 'f_combined_velocity', 'f_adjusted',
          'f_second_length', 'f_second_velocity')
FIELDS = ('energy', *DIPOLE, *VECTORS, *WAVE, *HIGHER)


def parent(text):
    """Remove only DCorr and optional explicit CIS(D) spin factors."""
    text = re.sub('  DCorr [14]\n', '  DCorr 0\n', text)
    return re.sub(r'  DoSCS true\n  SCSPar [^\n]*\n', '', text)


def write(data, root):
    for case, spec in data['cases'].items():
        for kind, text in (('corrected', spec['input']), ('parent', parent(spec['input']))):
            folder = root/case/kind
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(text)


def weak_scan(data, root, *, generate=False):
    """Bracket the loss of small f in the property file using its raw D and P."""
    for y in (12, 13.9, 14, 14.1, 14.5, 16, 18.9, 19.1, 19.2, 19.3, 20, 25, 30, 40, 50,
              60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900):
        template = data['cases']['weak_tiny']['input']
        text = template.replace('H .94 0.00001 ', f'H .94 {y*1.e-6:.7f} ')
        folder = root/f'{y:.1f}'
        if generate:
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(text)
            continue
        result = read(folder, text)
        e = result['energy'][0]
        d, p = result['dipole'][0], result['velocity'][0]
        yield dict(hydrogen_y_angstrom=y*1.e-6, from_d=2/3*e*np.dot(d, d), from_p=2/3*np.dot(p, p)/e,
                   f_length=result['f_length'][0], f_velocity=result['f_velocity'][0],
                   combined=result['f_combined_length'][0], adjusted=result['f_adjusted'][0],
                   fifth_combined=result['f_combined_length'][4], fifth_adjusted=result['f_adjusted'][4])


def _table(block, key):
    raw = block.split('&'+key+' [')[1].split('\n   &')[0]
    n, m = map(int, re.search(r'&Dim \((\d+),(\d+)\)', raw).groups())
    # Wide property tables repeat each row index in the second panel.
    rows = [[] for _ in range(n)]
    for idx, line in re.findall(r'^(\d+) +(.+)$', raw, re.M):
        rows[int(idx)].extend(map(float, line.split()))
    table = np.array(rows)
    if table.shape != (n, m) or not np.isfinite(table).all():
        raise ValueError('incomplete '+key)
    return table


def _strength(block, labels, energies, column):
    lines = re.findall(r'^\s*0-\d+A\s*->\s*(\d+)-(\d+)A\s+(.+)$', block, re.M)[:len(labels)]
    if ([(int(i), int(m)) for i, m, row in lines] != labels or
            not np.allclose([float(row.split()[0]) for i, m, row in lines],
                            energies, atol=5.1e-7, rtol=0.)):
        raise ValueError('inconsistent optical table')
    return np.array([float(row.split()[column]) for i, m, row in lines])


def _higher(out, labels, energies):
    result = {}
    heading = ('ABSORPTION SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE '
               '+ ELECTRIC QUADRUPOLE SPECTRUM')
    blocks = out.split(heading)[1:]
    suffixes = ('', '(Velocity)', '(origin adjusted)', '(Origin Independent, Length)',
                '(Origin Independent, Velocity)')
    if [q.splitlines()[0].strip() for q in blocks] != list(suffixes):
        raise ValueError('unexpected higher multipole tables')
    for key, block in zip(HIGHER, blocks):
        result[key] = _strength(block, labels, energies, 6)
    return result


def read(folder, text):
    """Check echoed input and all four spectral tables against CIS root energies."""
    out = (folder/'calc.out').read_text()
    prop = (folder/'calc.property.txt').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', out, re.M)
    _, mult = map(int, re.search(r'\* xyz (-?\d+) (\d+)', text).groups())
    count = int(re.search(r'NRoots (\d+)', text)[1])
    dcorr = int(re.search(r'DCorr (\d+)', text)[1])
    mode = 'CIS' if '%cis' in text else ('TDA' if 'TDA true' in text else 'TD-DFT')
    blocks = 2 if 'Triplets true' in text else 1
    if ((folder/'calc.inp').read_text() != text or echo[:-1] != text.splitlines()
            or not echo or echo[-1].strip() != '****END OF INPUT****'
            or 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out
            or 'SCF CONVERGED AFTER' not in out or _scalar(prop, 'Converged') != 'true'
            or out.count('*** DAVIDSON DONE ***') != blocks
            or out.count('DOUBLES CORRECTION') != (blocks if dcorr else 0)):
        raise ValueError(f'{folder}: expected converged ORCA run and matching input')
    geometry = prop.split('&CartesianCoordinates')[1].split('$End')[0].splitlines()[1:]
    atoms = [row.split() for row in text.split('* xyz ')[1].splitlines()[1:-1]]
    coords = np.array([v[1:] for v in atoms], dtype=float)/BOHR
    if ([q.split()[0] for q in geometry] != [q[0] for q in atoms]
            or not np.allclose(np.array([q.split()[1:] for q in geometry], dtype=float),
                               coords, atol=1.e-11, rtol=0.)):
        raise ValueError(f'{folder}: inconsistent geometry')
    if 'RIJK' in text and 'NoCOSX' not in text:
        if 'RI-JK (J+K treated both via RI)' not in out:
            raise ValueError(f'{folder}: expected SCF RI-JK')
        if 'RITrafo(CIS)' in text:
            if ('Use RI transformed integrals' not in out
                    or not re.search(r'Aux basis identifier\s+[.]+\s+AUXC', out)):
                raise ValueError(f'{folder}: expected transformed response with AuxC')
        elif 'RIJK=' not in out:
            raise ValueError(f'{folder}: expected AO RI-JK response')
    elif ('RIJONX' in text or 'RIJK' in text) and not ('RIJ=' in out and 'ONX=' in out):
        raise ValueError(f'{folder}: expected RI-J with analytical exchange')
    cis = prop.split('$CIS_Energies\n')[1].split('$End')[0]
    if (_scalar(cis, 'mode') != mode or int(_scalar(cis, 'dCorr')) != dcorr
            or not np.array_equal(_array(cis, 'Root'), np.tile(range(count), blocks))
            or not np.array_equal(_array(cis, 'Mult'), np.repeat([mult, mult+2][:blocks], count))):
        raise ValueError(f'{folder}: unexpected root blocks')
    reference = float(_scalar(cis, 'e0'))
    energy = _array(cis, 'totalEnergy')-reference
    if not np.all(np.isfinite(energy) & (energy > 0)):
        raise ValueError(f'{folder}: invalid energies')
    tables, labels = {}, None
    spectra = r'^\$\w+_(Absorption|ECD)_Spectrum\n(.*?)^\$End'
    for kind, block in re.findall(spectra, prop, re.M | re.S):
        key = kind, _scalar(block, 'Representation')
        states, spins = _table(block, 'States'), _table(block, 'Multiplicities')
        ids = [(int(i), int(m)) for i, m in zip(states[:, 2], spins[:, 1])]
        if (key in tables or len(ids) != count*blocks or len(set(ids)) != len(ids)
                or np.any(states[:, :2]) or np.any(spins[:, 0] != mult)
                or (labels is not None and ids != labels)):
            raise ValueError(f'{folder}: inconsistent transition labels')
        tables[key] = _table(block, 'ExcitationEnergies')
        labels = ids
    expected = {(kind, g) for kind in ('Absorption', 'ECD') for g in ('Length', 'Velocity')}
    if set(tables) != expected:
        raise ValueError(f'{folder}: expected absorption and ECD in both gauges')
    if blocks == 2 and any(m not in (1, 3) or i < 1 or i > count for i, m in labels):
        raise ValueError(f'{folder}: invalid singlet or triplet label')
    # Restricted root labels restart in the triplet block. Unrestricted
    # labels have a single root index, even when OPS prints different spins.
    index = np.array([i-1+(count if blocks == 2 and m == 3 else 0) for i, m in labels])
    if not np.array_equal(np.sort(index), np.arange(len(energy))):
        raise ValueError(f'{folder}: root labels do not cover the CIS blocks')
    e = energy[index]
    if (np.any(np.diff(e) < -1.e-10)
            or any(not np.allclose(t[:, 0], EV*e, atol=2.e-10, rtol=0.) for t in tables.values())):
        raise ValueError(f'{folder}: spectrum and root energies differ')

    al, av = [tables['Absorption', g] for g in ('Length', 'Velocity')]
    el, ev = [tables['ECD', g] for g in ('Length', 'Velocity')]
    if (np.any(al[:, 6::2]) or np.any(av[:, 6::2]) or np.any(el[:, 5::2])
            or not np.array_equal(el[:, 4:], ev[:, 4:])):
        raise ValueError(f'{folder}: expected real moment columns in both gauges')
    d, p, m = al[:, 5::2], av[:, 5::2], el[:, 4::2]

    def dot(a, b):
        return np.sum(a*b, axis=1)

    predicted = [dot(d, d), dot(p, p), 2/3*e*dot(d, d), 2/3*dot(p, p)/e,
                 -dot(d, m), dot(p, m)/e]
    values = [al[:, 4], av[:, 4], al[:, 3], av[:, 3], el[:, 3]/CGS, ev[:, 3]/CGS]
    if not np.allclose(values, predicted, atol=2.e-11, rtol=0.):
        raise ValueError(f'{folder}: inconsistent signed moments or strengths')
    data = dict(zip(DIPOLE, values[2:]))
    # Express the three real columns in OPS conventions, up to ONE joint phase.
    data.update(dipole=d, velocity=-p, angular_momentum=-2*m)
    if 'DecomposeFosc true' in text:
        data.update(_higher(out, labels, e*EV))
    if 'DoFullSemiclassical true' in text:
        for key, heading in zip(WAVE, ('ABSORPTION', 'CD')):
            block = out.split(heading+' SPECTRUM VIA FULL SEMI-CLASSICAL FORMULATION')[1]
            data[key] = _strength(block, labels, e*EV, 3)
        data['R_semiclassical'] /= CGS
    back = np.argsort(index)
    return dict(reference=reference, energy=energy.tolist(), order=(index+1).tolist(),
                multiplicity=np.array(labels)[back, 1].tolist(),
                **{k: v[back].tolist() for k, v in data.items()})


def collect(data, root):
    cases = {}
    for name, spec in data['cases'].items():
        text = spec['input']
        x = read(root/name/'corrected', text)
        y = read(root/name/'parent', parent(text))
        if abs(x['reference']-y['reference']) > 5.e-9 or x['multiplicity'] != y['multiplicity']:
            raise ValueError(f'{name}: SCF or root labels changed with the correction')
        cases[name] = dict(spec, corrected=x, parent=y)
    return dict(version='ORCA 7.0.0', units='atomic', cases=cases)


def archive_text(data, level=0):
    """One numerical array per line, keeping all components of a vector together."""
    if not isinstance(data, dict):
        return json.dumps(data, allow_nan=False)
    indent = '  '*level
    fields = [f'{indent}  {json.dumps(k)}: {archive_text(v, level+1)}' for k, v in data.items()]
    return '{\n' + ',\n'.join(fields) + '\n' + indent + '}'


def phase(reference, actual):
    """One real state phase using all three signed vectors, including dark lines."""
    signal = sum(np.sum(np.asarray(reference[k])*actual[k], axis=1) for k in VECTORS)
    return np.where(signal < 0., -1., 1.)


def _errors(reference, actual):
    signs = phase(reference, actual)
    errors = dict(phase=signs.tolist())
    for k in FIELDS:
        if k not in reference:
            continue
        target = np.array(reference[k])
        if k in VECTORS:
            target *= signs[:, None]
        errors[k] = np.subtract(actual[k], target).tolist()
    return errors


def pairs(data):
    """Check the energy-only update *within* ORCA, before comparing codes."""
    for name, spec in data['cases'].items():
        corrected, parent_row = spec['corrected'], spec['parent']
        ratio = np.divide(corrected['energy'], parent_row['energy'])
        expected = dict(parent_row, energy=corrected['energy'],
                        f_length=parent_row['f_length']*ratio,
                        f_velocity=parent_row['f_velocity']/ratio,
                        R_velocity=parent_row['R_velocity']/ratio)
        # Apply the ratios only to dipolar strengths.
        expected = {k: v for k, v in expected.items() if k not in WAVE+HIGHER}
        yield dict(case=name, parent_order=parent_row['order'], corrected_order=corrected['order'],
                   errors=_errors(expected, corrected))


def molecule(text, native_angstrom=False):
    """Match the printout in Bohr or test the effect of the two conversion factors."""
    charge, mult = map(int, re.search(r'\* xyz (-?\d+) (\d+)', text).groups())
    atoms = [row.split() for row in text.split('* xyz ')[1].splitlines()[1:-1]]
    coords = np.array([v[1:] for v in atoms], dtype=float)
    if not native_angstrom:
        coords /= BOHR
    return gto.M(atom=[(q[0], xyz) for q, xyz in zip(atoms, coords)], basis='def2-svp',
                 unit='Angstrom' if native_angstrom else 'Bohr', charge=charge,
                 spin=mult-1, verbose=0)


def _evaluate(spec, gpu, level, fit, solver, angular_points, native_angstrom):
    text = spec['input']
    mol = molecule(text, native_angstrom)
    mf = build(mol, spec['model'], gpu=gpu, level=level,
               fit=spec['fit'] if fit == 'auto' else fit, hole=spec.get('hole'))
    n = int(re.search(r'NRoots (\d+)', text)[1])
    kind = 'frozen' if spec['frozen'] else 'full'
    rows = []
    for singlet in ((True, False) if 'Triplets true' in text else (True,)):
        td = solve(mf, tda=spec['mode'] == 'tda', singlet=singlet, nroots=n,
                   window=kind, solver=solver)
        rows.append(dh_td_strength.analyze(
            td, spec['model'], auxbasis=AUX, scaling=spec['scaling'], doubles=spec['doubles'],
            semiclassical='DoFullSemiclassical true' in text, angular_points=angular_points))

    def join(rows):
        result = {k: np.concatenate([r[k] for r in rows]).tolist()
                  for k in FIELDS if k in rows[0]}
        return dict(**result, order=(np.argsort(result['energy'], kind='stable')+1).tolist())

    spin = None
    if spec.get('hole'):
        a, b = host(mf.make_rdm1())
        orbital_spin = np.diag((a-b) @ host(mf.get_ovlp()))
        spin = [float(orbital_spin[i:j].sum()) for _, _, i, j in mol.aoslice_by_atom()]
    return dict(corrected=join(rows), parent=join([r['parent'] for r in rows]),
                mulliken_spin=spin, hole=spec.get('hole'),
                reference=float(mf.e_tot), reference_s2=rows[0].get('reference_s2'),
                residual=max(float(np.max(r['root_residual'])) for r in rows),
                backend=rows[0]['backend'], parent_fit=rows[0]['doubles_result']['parent_fit'])


def transformed(data=None, *, case='crossing_ri-jk-transform', auxbasis=AUX):
    """Isolate the CIS integral choice on fixed, converged RI-JK orbitals.

    This small CPU control explicitly constructs the singlet and triplet
    matrices with a separate RI fit. The public driver uses one parent
    fit consistently for both SCF and response.
    """
    from pyscf import df
    from electrolites import _utd, cis_d, ops
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    spec = data['cases'][case]
    mol = molecule(spec['input'])
    mf = build(mol, fit='ri-jk')
    c = mf.mo_coeff
    n = mol.nelectron//2
    o, v = c[:, :n], c[:, n:]
    gap = mf.mo_energy[None, n:]-mf.mo_energy[:n, None]
    aux = df.make_auxmol(mol, auxbasis)
    metric = aux.intor('int2c2e')
    a = df.incore.aux_e2(mol, aux, aosym='s1')
    mo = np.einsum('ip,jq,ijP->pqP', c, c, a, optimize=True)
    weights = np.linalg.solve(metric, mo.reshape(-1, aux.nao).T).T.reshape(mo.shape)
    direct = np.einsum('iaP,jbP->iajb', mo[:n, n:], weights[:n, n:], optimize=True)
    exchange = np.einsum('ijP,abP->iajb', mo[:n, :n], weights[n:, n:], optimize=True)
    factors = cis_d._factors(mol, c, AUX, np)
    count = len(spec['corrected']['energy'])//2
    results = []
    for sign in (1, -1):
        a = ((1+sign)*direct-exchange).reshape(gap.size, gap.size)
        values, vectors = np.linalg.eigh(np.diag(gap.ravel())+a)
        e = values[:count]
        x = vectors[:, :count].T.reshape((count,)+gap.shape)
        delta = np.array([cis_d._pair_terms(factors, gap, w, b, sign, np, 4, 1.e-8)[0].sum()
                          for w, b in zip(e, x)])
        p = np.sqrt(2.)*x if sign == 1 else np.zeros_like(x)
        channel = _utd.Channel(o, v, x, p, p)
        states = _utd.States((channel,), e+delta, True, np.zeros_like(e))
        results.append(ops._sticks(mf.TDA(), states, ops.gauge_origin(mol, 'mass'),
                                   True, True, 110, parent_energy=e, circular=True))
    errors = {}
    for kind in ('corrected', 'parent'):
        rows = results if kind == 'corrected' else [r['parent'] for r in results]
        actual = {k: np.concatenate([r[k] for r in rows]) for k in FIELDS}
        errors[kind] = _errors(spec[kind], actual)
    return dict(case=case, auxbasis=auxbasis, naux=aux.nao, errors=errors)


def compare(data=None, *, cases=(), gpu=False, level=3, fit='auto',
            solver='dense', angular_points=110, native_angstrom=False, other_hole=False):
    """Resolve each original root first, even if the energy order changes."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    for case in cases or data['cases']:
        spec = data['cases'][case]
        if other_hole:
            if not spec.get('hole'):
                raise ValueError('--other-hole requires a peroxide cation case')
            spec = dict(spec, hole='right' if spec['hole'] == 'left' else 'left')
        actual = _evaluate(spec, gpu, level, fit, solver, angular_points, native_angstrom)
        errors = {k: _errors(spec[k], actual[k]) for k in ('corrected', 'parent')}
        yield dict(case=case, level=level, errors=errors, **actual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--transformed', action='store_true')
    group.add_argument('--pairs', action='store_true')
    group.add_argument('--write-weak', type=Path)
    group.add_argument('--collect-weak', type=Path)
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--angular-points', type=int, default=110)
    parser.add_argument('--solver', choices=('dense', 'iterative', 'auto'), default='dense')
    parser.add_argument('--fit', choices=('auto', 'conventional', 'ri-j', 'ri-jk'), default='auto')
    parser.add_argument('--native-angstrom', action='store_true')
    parser.add_argument('--other-hole', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    data = json.loads(ARCHIVE.read_text())
    if args.write:
        write(data, args.write)
    elif args.write_weak or args.collect_weak:
        for row in weak_scan(data, args.write_weak or args.collect_weak, generate=bool(args.write_weak)):
            print(json.dumps(row, allow_nan=False))
    elif args.transformed:
        for fit in ('def2-universal-jkfit', AUX):
            print(json.dumps(transformed(data, auxbasis=fit), allow_nan=False))
    elif args.collect:
        print(archive_text(collect(data, args.collect)))
    else:
        if args.fast_jk:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
        records = pairs(data) if args.pairs else compare(
            data, cases=args.cases, gpu=args.gpu, level=args.level, fit=args.fit,
            solver=args.solver, angular_points=args.angular_points, native_angstrom=args.native_angstrom,
            other_hole=args.other_hole)
        for row in records:
            print(json.dumps(row, allow_nan=False), flush=True)
