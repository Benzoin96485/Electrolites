"""Recreate or audit the independent ORCA 7.0.0 RI-ADC controls.

    python -m benchmarks.adc_ri_orca --inputs NEW_DIR
    python -m benchmarks.adc_ri_orca --run NEW_DIR --orca /absolute/path/to/orca
    python -m benchmarks.adc_ri_orca --read DIR --save new.json
    python -m benchmarks.adc_ri_orca --audit

Never take the shell exit code as proof of convergence. The small two-root
helium runs include deliberate reproduction cases for an MDCI abort.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .adc_df_orca import WATER, deck


ARCHIVE = Path(__file__).with_name('data') / 'adc_ri_orca7.json'
EV = 27.2113834  # Empirical ratio from single-root ORCA property records.
FITS = ('cc-pVDZ/C', 'cc-pVTZ/C', 'cc-pVQZ/C', 'def2-SVP/C', 'def2-TZVP/C', 'def2-QZVPP/C')
HELD = {
    'bend': ('cc-pVDZ', 'O .02 .10 .05; H .1 .85 .69; H -.5 -.7 .59', 0),
    'ammonia': ('cc-pVDZ', 'N 0 0 .1; H .2 .90 -.37; H -.93 -.13 -.24; H .43 -.7 -.19', 0),
    'ammonium': ('6-31G', 'N 0 0 .1; H .2 .90 -.37; H -.93 -.13 -.24; H .43 -.7 -.19; H -.03 .16 1.11', 1),
    'methanal': ('6-31G*', 'C 0 0 0; O 1.18 .02 .03; H -.55 .93 .05; H -.6 -.89 .1', 0),
    'peroxide': ('6-31G', 'O 0 0 0; O 1.46 0 0; H -.21 .95 .2; H 1.79 -.3 .88', 0),
    'methyl': ('6-31G', 'C 0 0 .1; H .2 1.01 -.37; H -.97 -.13 -.24; H .53 -.86 -.19', -1),
    'methane': ('6-31G', 'C .04 .01 .02; H .1 1.06 -.21; H -.98 -.16 -.28; H .47 -.64 -.67; H .3 -.28 .92', 0),
    'lithium': ('cc-pVDZ', 'Li -.1 .20 -.08; H .98 .59 .1; H -.87 1.20 .2', -1),
}
TRIPLES = (
    (5., 1., .25), (2., .4, .1), (10., 3., 1.), (2., 1., .4), (20., 4., .1),
    (20., 4., .5), (80., 8., .8), (64., 12., 2.), (.5, .15, .05), (4., 2., .4),
    (30., 5., 1.), (4., 1., .05), (2., .2, .05), (32., 8., .5), (9., 6., 3.),
    (5., 2., .6), (6., 3., .3), (2., .5, .125),
)
SMALL = dict(a=(2., .4), b=(3., .9), c=(5., .3), d=TRIPLES[1], e=TRIPLES[0],
             f=(4., .8, .4, .1))
OPTIONS = ('NRoots 1', 'NRoots 2', 'NRoots 2 DoLanczos true', 'NRoots 2 DoRootwise true',
           'NRoots 2 DoLeft true', 'NRoots 1 DoLanczos true', 'NRoots 1 DoRootwise true')


def water():
    tight, default = deck('ee', 'tight'), deck('ee', 'default')
    mdci = ' STol 1e-11 DTol 1e-10 CheckEachRoot true MaxIter 150'
    yield 'tight', tight
    yield 'default', default
    yield 'mdci', default.replace('NRoots 3', 'NRoots 3'+mdci)
    yield 'scf', tight.replace(mdci, '')
    yield 'strict', tight.replace('STol 1e-11 DTol 1e-10', 'STol 1e-13 DTol 1e-14')
    yield 'scf13', tight.replace(
        'TolE 1e-12 TolMaxP 1e-10 TolRMSP 1e-11',
        'Thresh 1e-14 TCut 1e-16 TolE 1e-13 TolMaxP 1e-12 TolRMSP 1e-12'
    ).replace('1e-10 TolG 1e-10 TolX 1e-10', '1e-12 TolG 1e-12 TolX 1e-12')
    # Preserve the archived labels. These remove STol and DTol respectively.
    yield 'scfstol', tight.replace(' STol 1e-11', '')
    yield 'scfdtol', tight.replace(' DTol 1e-10', '')
    atoms = WATER.replace('; ', '\n')
    yield 'mix', tight.replace(atoms, 'O 0 0 0\nH .45 .60 .49\nH -.48 -.64 .52')
    yield 'perm', tight.replace(atoms, 'O 0 0 0\nH .75 .49 0\nH -.8 .52 0')
    yield 'swap', tight.replace(atoms, 'O 0 0 0\nH 0 -.8 .52\nH 0 .75 .49')
    for aux in FITS[1:]:
        yield aux[:-2].lower(), tight.replace(FITS[0], aux)


def molecule(basis, atoms, charge, roots=3):
    text = deck('ee', 'tight').replace(' cc-pVDZ ', ' '+basis+' ')
    text = text.replace('xyz 0', f'xyz {charge}').replace('NRoots 3', f'NRoots {roots}')
    return text.replace(WATER.replace('; ', '\n'), atoms.replace('; ', '\n'))


def helium(exp):
    """One s primitive per shell and one for each distinct product exponent."""
    def shell(which, exps):
        rows = ''.join(f' S 1\n  1 {x:.9f} 1.0\n' for x in exps)
        return f' New{which}GTO He\n{rows} end\n'

    text = molecule('cc-pVDZ', 'He 0 0 0', 0, 1).replace(FITS[0], 'def2-SVP/C')
    aux = sorted({x+y for x in exp for y in exp}, reverse=True)
    section = shell('', exp) + shell('AuxC', aux)
    return text.replace('%scf', '%basis\n'+section+'end\n%scf')


def lithium():
    """Expand each contraction column explicitly. Pin the orbital d exponent."""
    from pyscf import gto

    def explicit(name, kind=''):
        blocks = []
        for angular, *terms in gto.basis.load(name, 'Li'):
            if not kind and angular == 2:
                terms = [[.1239, 1.]]
            for col in range(1, len(terms[0])):
                blocks.append(f"  {'SPDFGH'[angular]} {len(terms)}")
                for i, term in enumerate(terms, 1):
                    blocks.append(f'   {i} {term[0]:.15g} {term[col]:.15g}')
        return ' New'+kind+'GTO Li\n'+'\n'.join(blocks)+'\n end\n'

    text = molecule(*HELD['lithium']).replace('! RHF', '! PrintBasis RHF')
    ao, aux = explicit('cc-pvdz'), explicit('cc-pvdz-ri', 'AuxC')
    for name, sec in [('auto', ''), ('ao', ao), ('aux', aux), ('both', ao+aux)]:
        yield name, text.replace('%scf', '%basis\n'+sec+'end\n%scf') if sec else text


def inputs():
    for kind in ('ee', 'ip', 'ea'):
        for mode in ('simple', 'default', 'tight', 'right'):
            yield f'adc_orca7/{kind}_{mode}', deck(kind, mode)
    for name, text in water():
        yield 'v1/'+name, text
    for name, exp in SMALL.items():
        yield 'mini/he-'+name, helium(exp)
    for basis in ('STO-3G', '6-31G', '6-31G*', 'cc-pVDZ'):
        for name, atoms, roots, charge in (
                ('he', 'He 0 0 0', 1, 0), ('heh', 'He 0 0 0; H 0 0 .65', 1, 1),
                ('h2', 'H 0 0 0; H 0 0 .85', 1, 0), ('water', WATER, 3, 0)):
            if name == 'he' and basis == 'STO-3G':
                continue
            key = name+'-'+basis.lower().replace('*', 'd')
            yield 'mini/'+key, molecule(basis, atoms, charge, roots)
    for j, exp in enumerate(TRIPLES):
        yield f'heS/exp-{j:02}', helium(exp)
        yield f'heM/exp-{j:02}', helium(exp).replace('NRoots 1', 'NRoots 2')
    for j, opt in enumerate(OPTIONS):
        yield f'heM/opts-{j:02}', helium(TRIPLES[0]).replace('NRoots 1', opt)
    for name, case in HELD.items():
        yield 'held/'+name, molecule(*case)
    for name, text in lithium():
        yield 'li/'+name, text


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _fingerprint(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def _field(prop, name):
    fields = re.findall(r'^\s*&'+name+r' \[&Type "Double"\]\s+(\S+)', prop, re.M)
    _require(len(fields) == 1, f'missing or repeated {name}')
    return float(fields[0])


def _properties(path, n):
    prop = (path / 'calc.property.txt').read_text()
    ref, corr, total, final = (_field(prop, k) for k in (
        'groundRefEnergy', 'groundCorrEnergy', 'groundTotalEnergy', 'FinalEnergy'))
    return dict(reference=ref, correlation=corr, total=total, final=final, ev=_energies(prop, n))


def _energies(prop, n):
    # The various length / velocity / multipole tables use the same ordering.
    tables = prop.split('&ExcitationEnergies [')[1:]
    _require(tables, 'missing excitation energy array')
    energies = []
    for table in tables:
        lines = table.splitlines()
        _require(f'&Dim ({n},' in lines[0], 'incorrect array size')
        rows = [s.split() for s in lines[3:3+n]]
        _require([r[0] for r in rows] == [str(i) for i in range(n)], 'invalid array indices')
        energies.append([float(r[1]) for r in rows])
    _require(np.allclose(energies, energies[0], rtol=0, atol=1.e-10), 'conflicting tables')
    return energies[0]


def _validate(row, text, *, final_index=0, property_order=None):
    _require(row['input'] == _fingerprint(text), 'incorrect input')
    n = int(re.search(r'NRoots (\d+)', text)[1])
    kind = 'ip' if 'IP-ADC2' in text else 'ea' if 'EA-ADC2' in text else 'ee'
    _require(row['sector'] == kind, 'incorrect ADC sector')
    if not row['normal']:
        _require('ev' not in row and row['mdci_error'], 'unexpected incomplete result')
        return
    _require(not row['exit'] and not row['mdci_error'] and not row['blas_error']
             and row['converged'], 'abnormal result')
    _require(len(row['ev']) == len(row['rhs']) == n, 'incorrect root count')
    _require(len(row['singles']) == n, 'incorrect amplitude root count')
    omega = np.array(row['ev'])/EV
    rhs = np.asarray(row['rhs'])
    if property_order is not None:
        _require(sorted(property_order) == list(range(1, n+1)), 'invalid property labels')
        rhs = rhs[np.array(property_order)-1]
    _require(np.max(abs(omega-rhs)) <= 5.01e-7, 'RHS does not match property data')
    _require(abs(row['total']-row['reference']-row['correlation']) < 1.e-11, 'inconsistent MP2')
    _require(0 <= final_index < n and abs(row['final']-row['total']-omega[final_index]) < 1.e-10,
             'inconsistent final energy')


def _read_output(path, text):
    _require((path / 'calc.inp').read_text() == text, 'different deck')
    out = (path / 'calc.out').read_text()
    _require(re.findall(r'Program Version +(\S+)', out) == ['7.0.0'], 'unexpected program version')
    echo = [s.rstrip() for s in re.findall(r'^\|\s*\d+> (.*)$', out, re.M)]
    _require(echo and echo[-1].strip() == '****END OF INPUT****'
             and echo[:-1] == [s.rstrip() for s in text.splitlines()], 'wrong echoed deck')
    return out


def extract(path, text, *, match_final=False, property_order=None):
    out = _read_output(path, text)
    sector = re.findall(r'^ADC type\s+\.{3} (EE|IP|EA)-ADC', out, re.M)
    _require(len(sector) == 1, 'incorrect ADC header')
    status = int((path / 'status').read_text())
    normal = out.count('ORCA TERMINATED NORMALLY') == 1
    section = out.partition('ADC(2) RESULTS (RHS)')[2].partition('LHS')[0]
    rows = re.findall(r'^IROOT=\s+(\d+):\s+([-\d.]+) au', section, re.M)
    _require([int(i) for i, _ in rows] == list(range(1, len(rows)+1)), 'invalid root indices')
    threshold = re.findall(r'^Convergence threshold\s+\.{3} (\S+)', out, re.M)
    row = dict(input=_fingerprint(text), exit=status, sector=sector[0].lower(),
               normal=normal, converged='EOM iterations have converged' in out,
               mdci_error='error termination in MDCI' in out,
               blas_error='BLAS-ERROR' in out and 'INCOMPATIBLE MATRICES OR VECTORS' in out,
               threshold=float(threshold[-1]), rhs=[float(e) for _, e in rows])
    if normal:
        _require('FATAL ERROR' not in out and 'error termination' not in out,
                 'abnormal termination in apparently completed output')
        row.update(_properties(path, len(rows)))
        amps = re.split(r'^IROOT=', section, flags=re.M)[1:]
        pattern = r'^[ \t]*([+-]?[\d.]+)[ \t]+(\d+) ->\s+(\d+)[ \t]*$'
        row['singles'] = [[[int(i), int(a), float(x)] for x, i, a in
                           re.findall(pattern, part, re.M)] for part in amps]
        pair = re.search(r'^\s*([+-]?[\d.]+)\s+0 ->\s+1\s+0 ->\s+1\s*$', amps[0], re.M)
        if pair:
            row['pair_01'] = float(pair[1])
        if 'PrintBasis' in text:
            basis = out.split('# Basis set for element : Li\n NewGTO Li\n', 1)[1].split('end;', 1)[0]
            row['li_d'] = float(basis.split(' D 1 ')[1].split()[1])
    if normal and match_final:
        # A separately targeted root can differ from the first sorted
        # excitation in the property file. Keep the exact matching index.
        delta = np.abs(row['final']-row['total']-np.asarray(row['ev'])/EV)
        row['final_index'] = (int(delta.argmin()) if property_order is None
                              else property_order.index(1))
    _validate(row, text, final_index=row.get('final_index', 0), property_order=property_order)
    return row


def audit(cases):
    wanted = dict(inputs())
    _require(cases.keys() == wanted.keys(), 'case list differs')
    for key, text in wanted.items():
        row = cases[key]
        _validate(row, text)
        if key.startswith('heM/') and 'NRoots 2' in text and 'DoRootwise' not in text:
            _require(not row['normal'] and row['blas_error'] and not row['exit']
                     and not row['rhs'] and not row['converged'], key)
        elif row['sector'] != 'ee':
            _require(not row['normal'] and row['exit'] == 11
                     and row['converged'] and len(row['rhs']) == 3, key)
        else:
            _require(row['normal'], key)
    for key in ('auto', 'aux', 'ao', 'both'):
        _require(cases['li/'+key]['li_d'] == (.1144 if key in ('auto', 'aux') else .1239), key)
    return dict(count=len(cases), normal=sum(r['normal'] for r in cases.values()),
                zero_exit_abort=sum(not r['normal'] and not r['exit'] for r in cases.values()),
                charged_abort=sum(r['sector'] != 'ee' for r in cases.values()))


def archive(path=ARCHIVE):
    data = json.loads(path.read_text())
    _require(data['version'] == '7.0.0', 'wrong ORCA version')
    audit(data['cases'])
    return data['cases']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inputs', type=Path)
    mode.add_argument('--run', type=Path)
    mode.add_argument('--read', type=Path)
    mode.add_argument('--audit', action='store_true')
    parser.add_argument('--save', type=Path)
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    if bool(args.run) != bool(args.orca) or (args.save and not (args.read or args.run)):
        parser.error('--orca requires --run and vice versa. Use --save with --read or --run.')
    if args.audit:
        print(audit(archive()))
        return
    cases = {}
    for key, text in inputs():
        path = (args.run or args.inputs or args.read) / key
        if not args.read:
            path.mkdir(parents=True)
            (path / 'calc.inp').write_text(text)
            if args.inputs:
                continue
            with (path / 'calc.out').open('w') as fp:
                run = subprocess.run([str(args.orca.resolve()), 'calc.inp'], cwd=path,
                                     stdout=fp, stderr=subprocess.STDOUT)
            (path / 'status').write_text(str(run.returncode))
        try:
            cases[key] = extract(path, text)
        except Exception as exc:
            raise ValueError(f'{key} failed validation') from exc
    if cases:
        print(audit(cases))
        if args.save:
            with args.save.open('x') as fp:
                json.dump(dict(version='7.0.0', cases=cases), fp, indent=2)
                fp.write('\n')


if __name__ == '__main__':
    main()
