"""Replay two-phase ORCA 7 GSOLV and low-frequency PrintThermoChem controls.

--folder reads an existing tree. Add --orca /path/to/orca to generate a
fresh tree and --save to archive the extracted data. By default replay the
frequencies. --hessian projects the archived Cartesian Hessians, --scf runs
SCF and Hessians at the ORCA optimized structures and --optimize relaxes
both phases from the inputs. Use --gpu with --scf or --optimize.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf
from scipy import constants

from benchmarks.draco_orca import run
from benchmarks.isodensity_orca import _prepare
from benchmarks.vibrations import hessian_data
from electrolites import moist, moist_thermo as mt

DATA = Path(__file__).with_name('data')/'moist_gsolv_orca7.json'
UNITS = dict(energy='Eh', coords='bohr', hessian='Eh/bohr^2', frequency='cm^-1',
             mass='u', temperature='K', pressure='atm')
GEOM = {
    'water': 'O 0 0 .12\nH 0 .77 -.47\nH .1 -.75 -.46',
    'hf': 'H 0 0 0\nF 0 0 0.92',
    'co2': 'O 0 0 -1.15\nC 0 0 0\nO 0 0 1.15',
    'nh2': 'N .02 0 .1\nH 0 .80 -.5\nH .05 -.79 -.47',
    'h2o2': 'O -.73 -.04 .03\nO .73 -.01 -.04\nH -.94 .69 -.59\nH .94 .07 .91',
    'methanol': 'C 0 0 0\nO 1.417 .05 0\nH -.47 -.8 .53\nH -.4 .94 .48\n'
                'H -.24 -.04 -1.01\nH 1.8 -.77 .2',
}


@dataclass(frozen=True)
class Case:
    molecule: str
    cavity: str = 'SVDW-DROP'
    directives: str = ''
    model: str = 'CPCM'

    def deck(self):
        method = self.model.replace('-', '')
        spin = int(self.molecule == 'nh2')
        return f"""! HF def2-SVP VeryTightSCF NoSOSCF TightOpt Freq GSOLV {method}(water) {self.cavity}
%maxcore 1700
%moist Num_Leb 110 end
%freq CentralDiff true Increment .00125 NumHessTransInvar false TransInvar false {self.directives} end
%scf ConvCheckMode 0 Thresh 1e-14 TCut 1e-15 TolE 1e-11 TolG 1e-8 TolErr 1e-8 MaxIter 250 DirectResetFreq 1 end
* xyz 0 {spin+1}
{GEOM[self.molecule]}
*
"""

    def options(self):
        solvent = dict(method=self.model, eps=78.355, lebedev_order=17, point_potential=True)
        if self.cavity == 'SVDW-DROP':
            return dict(**solvent, cavity='DROP', scheme='ORCA7', wleb_prune=2)
        if self.cavity == 'ISWIG':
            return dict(**solvent, cavity='ISWIG', cut_f=1.e-10)
        return dict(**solvent, cavity='CFC-DROP')

    def mol(self, phase=None):
        atoms = GEOM[self.molecule] if phase is None else list(zip(phase['atoms'], phase['bohr']))
        return gto.M(atom=atoms, unit='Angstrom' if phase is None else 'Bohr',
                     basis='def2-svp', spin=int(self.molecule == 'nh2'), verbose=0)


_GRID = 'Temp 260, 300 Pressure 1.1, 1.7'
CASES = {
    'water': Case('water'),
    'water-rrho': Case('water', directives='QuasiRRHO false', model='IEF-PCM'),
    'hf': Case('hf', 'CFC-DROP', 'Temp 250, 298.15, 345 Pressure 2.0'),
    'hf-grid': Case('hf', 'CFC-DROP', _GRID),
    'nh2': Case('nh2', 'CFC-DROP', 'Temp 320 QRRHORefFreq 250'),
    'co2': Case('co2', directives='Temp 295 Pressure 1.5'),
    'h2o2': Case('h2o2', 'ISWIG', 'QRRHORefFreq 500 Temp 315'),
    'h2o2rr': Case('h2o2', 'ISWIG', 'QuasiRRHO false Temp 315'),
    'h2o2cut': Case('h2o2', 'ISWIG', 'QuasiRRHO true Temp 315 CutOffFreq 500'),
    'methanol': Case('methanol', 'ISWIG', 'Temp 240, 310, 425 Pressure 0.8 QRRHORefFreq 350'),
}
SCALED = {
    'water': dict(base='', rrho='QuasiRRHO false', rrho1='QuasiRRHO false CutOffFreq 1.0',
                  low='QuasiRRHO true CutOffFreq 0.1', rrho35='QuasiRRHO false CutOffFreq 35.0',
                  q35='QuasiRRHO true CutOffFreq 35.0', q50='QRRHORefFreq 50',
                  rrho40='QuasiRRHO false CutOffFreq 40.0'),
    'co2': dict(base='', rrho='QuasiRRHO false', low='QuasiRRHO true CutOffFreq 0.1', pp=_GRID),
}
REJECT = 'GSOLV with frequencies needs ! OPT'
FIELDS = dict(zpe='Zero point energy', u_vib='Thermal vibrational correction',
              u_rot='Thermal rotational correction', u_trans='Thermal translational correction',
              pv='Thermal Enthalpy correction', ts_elec='Electronic entropy',
              ts_vib='Vibrational entropy', ts_rot='Rotational entropy',
              ts_trans='Translational entropy', ts='Final entropy term', gibbs='G-E(el)')


def settings(directives):
    def values(label, default):
        found = re.search(label+r' ([\d., ]+)', directives)
        return [float(x) for x in found[1].split(',')] if found else [default]

    return dict(temperature=values('Temp', 298.15), pressure=values('Pressure', 1.),
                quasi_rrho='QuasiRRHO false' not in directives,
                reference_frequency=values('QRRHORefFreq', 100.)[0],
                cutoff=values('CutOffFreq', 1.)[0])


def _echo(path, inp, out):
    echo = re.findall(r'^\| *\d+> (.*)$', out, re.M)
    if (echo[:-1] != inp.splitlines() or 'Program Version 7.0.0' not in out
            or (path/'case.inp').read_text() != inp):
        raise ValueError(f'unexpected ORCA input at {path}')


def _table(block, options):
    def item(label):
        return re.search(r'^\s*'+re.escape(label)+r'\s+\.\.\.\s+(\S+)', block, re.M)[1]

    quasi = options['quasi_rrho']
    if item('Quasi RRHO') != str(quasi):
        raise ValueError('unexpected Quasi RRHO flag')
    if quasi:
        ref = re.search(r'reference frequency of ([.\d]+)', block)
        if (float(item('Cut-Off Frequency')) != options['cutoff']
                or float(ref[1]) != options['reference_frequency']):
            raise ValueError('unexpected Quasi RRHO settings')
    symmetry = re.search(r'Point Group:\s*(\S+), Symmetry Number:\s*(\d+)', block)
    terms = {k: float(item(label)) for k, label in FIELDS.items()}
    return dict(**terms, temperature=float(item('Temperature')), pressure=float(item('Pressure')),
                e_total=float(item('Electronic energy')), g_total=float(item('Final Gibbs free energy')),
                selected=list(map(float, re.findall(r'^freq\.\s+([\d.-]+)\s+E\(vib\)', block, re.M))),
                point_group=symmetry[1], symmetry_number=int(symmetry[2]))


def _phase(path, name, inp, blocks, options):
    text = (path/name).read_text()

    def rows(section):
        return text.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

    data = hessian_data(path, inp, rows)
    del data['input']
    data['states'] = [_table(block, options) for block in blocks]
    return data


def _gsolv(path, case, exe):
    inp = case.deck()
    out = _prepare(path, inp, exe)
    _echo(path, inp, out)
    options = settings(case.directives)
    n = len(GEOM[case.molecule].splitlines())
    k = len(options['temperature'])*len(options['pressure'])
    blocks = out.split('THERMOCHEMISTRY AT ')[1:]
    leb = 'num_leb' if case.cavity == 'ISWIG' else 'Number of Leb. points'
    if (len(blocks) != 2*k or out.count('THE OPTIMIZATION HAS CONVERGED') != 2
            or out.count('Calculating gradient on displaced geometry') != 6*n
            or 'GSOLV: the frequencies in solution are numerical' not in out
            or 'moist version: 1.2.1-alpha' not in out
            or f'Components used: {case.cavity} CAVITY, {case.model}' not in out
            or not re.search(r'Numerical increment\s+\.\.\.\s+1.250e-03 bohr', out)
            or not re.search(r'ESP integrals +\.\.\. +point\s*$', out, re.M)
            or not re.search(r'Epsilon +\.\.\. +78\.355000', out)
            or not re.search(re.escape(leb)+r' +\.\.\. +110\b', out)
            or (case.cavity != 'ISWIG' and not re.search(r'WLEB_PRUNE \(DROP\) +\.\.\. +2\b', out))):
        raise ValueError(f'unexpected GSOLV workflow at {path}')
    summary = out.split('SOLVATION FREE ENERGY (GSOLV)')[-1]
    if ('optimized in each phase' not in summary or 'no 1 atm -> 1 M correction' not in summary
            or f"({options['temperature'][0]:.2f} K;" not in summary):
        raise ValueError(f'unexpected GSOLV standard state at {path}')

    def energy(label):
        return float(re.search(r'^\s*'+re.escape(label)+r' +([-.\d]+)', summary, re.M)[1])

    totals = dict(e_gas=energy('E(gas)'), e_solution=energy('E(solution)'),
                  model=energy(f'moist energy ({case.model})'),
                  solute=energy('solute polarization and relaxation'),
                  dgsolv=energy('dGsolv = E(solution) - E(gas)'),
                  g_gas=energy('G(gas)'), g_solution=energy('G(solution)'),
                  dgsolv_T=energy('dGsolv(T) = G(solution) - G(gas)'),
                  thermal=energy('thermal (ZPE, H, -TS)'))
    return dict(input=inp, summary=totals,
                gas=_phase(path, 'case_gas.hess', inp, blocks[:k], options),
                solution=_phase(path, 'case.hess', inp, blocks[k:], options))


def _scaled_deck(gas, directives):
    coords = '\n'.join(' '.join([a, *(f'{v:.12f}' for v in x)])
                       for a, x in zip(gas['atoms'], gas['bohr']))
    return f"""! HF def2-SVP PrintThermoChem Bohrs
%geom InHessName "source.hess" end
%freq {directives} end
* xyz 0 1
{coords}
*
"""


def _scaled(folder, exe, gas, name, power, tag):
    """Scale only the Cartesian matrix. ORCA must re-diagonalize the input."""
    directives = SCALED[name][tag]
    inp = _scaled_deck(gas, directives)
    path = folder/('scaled-'+name)/f'{power}-{tag}'
    text = (folder/name/'case_gas.hess').read_text()
    original = text.split('$hessian\n')[1].split('$')[0]
    block = re.sub(r'[+-]?\d\.\d+E[+-]\d+', lambda m: f'{float(m[0])*10.**(-power):.10E}',
                   original)
    source = text.replace(original, block)
    if exe:
        path.mkdir(parents=True)
        (path/'source.hess').write_text(source)
        (path/'case.inp').write_text(inp)
        with (path/'case.out').open('w') as f:
            subprocess.run([str(exe), 'case.inp'], cwd=path, stdout=f, stderr=subprocess.STDOUT,
                           check=True, timeout=300)
    out = (path/'case.out').read_text()
    _echo(path, inp, out)
    if (source != (path/'source.hess').read_text() or 'ORCA TERMINATED NORMALLY' not in out
            or 'THERMOCHEMISTRY ANALYSIS' not in out):
        raise ValueError(f'incomplete PrintThermoChem control at {path}')
    freq = [float(x) for x in re.findall(r'^\s*\d+: +([.\d-]+) cm\*\*-1', out, re.M)]
    blocks = out.split('THERMOCHEMISTRY AT ')[1:]
    return dict(input=inp, factor=10.**(-power), frequency=freq,
                states=[_table(b, settings(directives)) for b in blocks])


def _controls():
    for name, opts in SCALED.items():
        for power, tag in product((4, 7), opts):
            yield f'{name}-{power}-{tag}', name, power, tag


def _rejection():
    return CASES['hf'].deck().replace('TightOpt ', '')


def generate(folder, exe=None, workers=1):
    path = folder/'no-opt'
    if exe:
        try:
            run(exe, path, _rejection())
        except subprocess.CalledProcessError:
            pass
    out = (path/'case.out').read_text()
    _echo(path, _rejection(), out)
    if REJECT not in out or 'ORCA TERMINATED NORMALLY' in out:
        raise ValueError('expected a GSOLV frequency rejection at a fixed geometry')

    def job(key):
        return key, _gsolv(folder/key, CASES[key], exe)

    def scaled(args):
        key, name, power, tag = args
        return key, _scaled(folder, exe, cases[name]['gas'], name, power, tag)

    with ThreadPoolExecutor(workers) as pool:
        cases = dict(pool.map(job, CASES))
        controls = dict(pool.map(scaled, _controls()))
    return _validate(dict(program='ORCA 7.0.0', moist='1.2.1-alpha', units=UNITS,
                          rejected=dict(input=_rejection(), message=REJECT),
                          cases=cases, scaled=controls))


def _modes(case, phase):
    return np.array(phase['frequency'][5 if case.molecule in ('co2', 'hf') else 6:])


def _check_states(rows, freq, directives, energy):
    opts = settings(directives)
    grid = list(product(opts['temperature'], opts['pressure']))
    selected = freq[freq >= opts['cutoff']]
    if len(rows) != len(grid):
        raise ValueError('missing thermochemistry state')
    for row, state in zip(rows, grid):
        u = sum(row[k] for k in ('zpe', 'u_vib', 'u_rot', 'u_trans', 'pv'))
        ts = sum(row['ts_'+k] for k in ('elec', 'vib', 'rot', 'trans'))
        if ((row['temperature'], row['pressure']) != state or row['symmetry_number'] < 1
                or not np.isfinite([row[k] for k in (*FIELDS, 'e_total', 'g_total')]).all()
                or len(row['selected']) != len(selected)
                or not np.allclose(row['selected'], selected, atol=.0051, rtol=0.)
                or abs(row['e_total']-energy) > 6.e-9
                or abs(ts-row['ts']) > 3.e-8 or abs(u-row['ts']-row['gibbs']) > 4.e-8
                or abs(energy+row['gibbs']-row['g_total']) > 1.2e-8):
            raise ValueError('inconsistent thermochemistry table')


def _validate(data):
    if (data['program'] != 'ORCA 7.0.0' or data['moist'] != '1.2.1-alpha' or data['units'] != UNITS
            or data['rejected'] != dict(input=_rejection(), message=REJECT)
            or set(data['cases']) != set(CASES)
            or set(data['scaled']) != {item[0] for item in _controls()}):
        raise ValueError('unexpected ORCA reference collection')
    for name, case in CASES.items():
        row = data['cases'][name]
        r = row['summary']
        if (row['input'] != case.deck() or not np.isfinite(list(r.values())).all()
                or abs(r['e_solution']-r['e_gas']-r['dgsolv']) > 2.e-9
                or abs(r['model']+r['solute']-r['dgsolv']) > 2.e-9
                or abs(r['g_solution']-r['g_gas']-r['dgsolv_T']) > 2.e-9
                or abs(r['dgsolv']+r['thermal']-r['dgsolv_T']) > 2.e-9):
            raise ValueError(f'inconsistent GSOLV summary for {name}')
        atoms = [a.split()[0] for a in GEOM[case.molecule].splitlines()]
        n = 3*len(atoms)
        for p in ('gas', 'solution'):
            phase = row[p]
            if (phase['atoms'] != atoms or np.shape(phase['bohr']) != (len(atoms), 3)
                    or len(phase['mass']) != len(atoms) or min(phase['mass']) <= 0.
                    or phase['mass'] != row['gas']['mass'] or len(phase['frequency']) != n
                    or [len(v) for v in phase['hessian_upper']] != list(range(n, 0, -1))
                    or not np.isfinite(np.concatenate([*phase['bohr'], phase['mass'],
                                                        *phase['hessian_upper'], phase['frequency']])).all()
                    or abs(r['g_'+p]-phase['states'][0]['g_total']) > 6.e-9):
                raise ValueError(f'inconsistent Hessian record for {name} {p}')
            _check_states(phase['states'], _modes(case, phase), case.directives, r['e_'+p])
    for key, name, power, tag in _controls():
        gas = data['cases'][name]['gas']
        item = data['scaled'][key]
        opts = SCALED[name][tag]
        scale = 10.**(-power)
        if (item['input'] != _scaled_deck(gas, opts) or item['factor'] != scale
                or len(item['frequency']) != len(gas['frequency'])
                or not np.allclose(item['frequency'], np.sqrt(scale)*np.array(gas['frequency']),
                                   atol=.0051, rtol=0.)):
            raise ValueError(f'inconsistent scaled force matrix for {key}')
        _check_states(item['states'], np.sqrt(scale)*_modes(CASES[name], gas), opts, 0.)
    return data


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def matrix(phase):
    rows = phase['hessian_upper']
    h = np.empty((len(rows),)*2)
    for i, values in enumerate(rows):
        h[i, i:] = h[i:, i] = values
    return h


def _reference(mol, gpu):
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
        mf.direct_scf = False
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-7, 250
    return mf


def _pair(case, entry, mode, gpu):
    gas, solution, ref = entry['gas'], entry['solution'], entry['summary']
    g, s = case.mol(gas), case.mol(solution)
    opts = dict(**settings(case.directives), mass=gas['mass'])
    if mode == 'optimize':
        out = moist.gsolv(_reference(case.mol(), gpu), optimize=True, thermal=opts, **case.options())
        return out['thermochemistry'], out['model']
    if mode == 'scf':
        vacuum = _reference(g, gpu).run()
        wet = moist.attach(_reference(s, gpu), **case.options())
        wet.kernel(vacuum.make_rdm1())
        return mt.kernel(vacuum, wet, **opts), float(wet.scf_summary['e_solvent'])
    opts.update(e_gas=ref['e_gas'], e_solution=ref['e_solution'])
    if mode == 'hessian':
        return mt.from_hessians(g, s, matrix(gas), matrix(solution), **opts), None
    if mode == 'frequency':
        return mt.from_frequencies(g, s, _modes(case, gas), _modes(case, solution), **opts), None
    raise ValueError(f'unknown comparison mode {mode}')


def _deviation(pairs):
    if any(got['symmetry_number'] != ref['symmetry_number']
           or len(got['frequency']) != len(ref['selected'])
           or (got['temperature'], got['pressure']) != (ref['temperature'], ref['pressure'])
           for got, ref in pairs):
        raise ValueError('mismatched thermochemical states or modes')
    return {key: float(max(abs(got[key]-ref[key]) for got, ref in pairs)) for key in FIELDS}


def compare(name, entry, mode='frequency', gpu=False):
    """Signed first-state errors and maximum absolute errors over all states."""
    case, ref = CASES[name], entry['summary']
    report, model = _pair(case, entry, mode, gpu)
    pairs = []
    freq_error, dg_error = [], []
    for phase in ('gas', 'solution'):
        pairs.extend(zip((row[phase] for row in report['states']), entry[phase]['states'], strict=True))
        freq_error.append(abs(report[phase]['all_frequencies']-_modes(case, entry[phase])).max())
    for row, g, s in zip(report['states'], entry['gas']['states'], entry['solution']['states']):
        dg_error.append(abs(row['dgsolv_T']-(s['g_total']-g['g_total'])))
    errors = {k: report[k]-ref[k] for k in ('e_gas', 'e_solution', 'dgsolv', 'thermal', 'dgsolv_T')}
    if model is not None:
        errors['model'] = model-ref['model']
    return dict(name=name, mode=mode, gpu=gpu, **errors, max_frequency=float(max(freq_error)),
                max_dgsolv_T=float(max(dg_error)), phase_max=_deviation(pairs))


def _inertia_control(result, ref):
    # Keep frequencies, temperature and weighting identical. Only the reduced
    # inertia changes, shifting TS by kT/2 times the log of its ratio.
    inertia = result['inertia']
    choices = dict(isotropic=inertia.mean(), nonzero=inertia[1:].mean(), fixed=1.e-44)
    nu = result['frequency']*(100.*constants.c)
    mu = constants.h/(8*np.pi**2*nu)
    rt = constants.k*result['temperature']/constants.physical_constants['Hartree energy'][0]
    target = result['ts_vib']-ref['ts_vib']
    errors = {}
    for key, mean in choices.items():
        ratio = (1./mu+1./choices['isotropic'])/(1./mu+1./mean)
        errors[key] = target+.5*rt*(np.log(ratio) @ (1.-result['weight']))
    return errors


def compare_scaled(data):
    pairs = []
    inertia = {}
    for key, name, power, tag in _controls():
        case, item = CASES[name], data['scaled'][key]
        gas = data['cases'][name]['gas']
        mol = case.mol(gas)
        freq = _modes(case, gas)*np.sqrt(item['factor'])
        opts = settings(SCALED[name][tag])
        for row in item['states']:
            opts.update(temperature=row['temperature'], pressure=row['pressure'])
            result = mt.thermochemistry(mol, freq, mass=gas['mass'], **opts)
            pairs.append((result, row))
            if key in ('co2-4-base', 'co2-7-low'):
                inertia[key] = _inertia_control(result, row)
    return dict(name='scaled', count=len(pairs), phase_max=_deviation(pairs),
                ts_vib_error_by_inertia=inertia)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--case', choices=CASES, nargs='+')
    parser.add_argument('--gpu', action='store_true')
    group = parser.add_mutually_exclusive_group()
    for mode in ('hessian', 'scf', 'optimize'):
        group.add_argument('--'+mode, action='store_const', const=mode, dest='mode')
    parser.set_defaults(mode='frequency')
    args = parser.parse_args()
    if (args.orca or args.save) and not args.folder:
        parser.error('specify --folder to run ORCA or save an extracted reference')
    if args.gpu and args.mode not in ('scf', 'optimize'):
        parser.error('--gpu requires --scf or --optimize')
    if args.folder:
        exe = args.orca.resolve() if args.orca else None
        data = generate(args.folder, exe, args.workers)
        if args.save:
            args.data.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        data = read(args.data)
    for name in args.case or CASES:
        print(json.dumps(compare(name, data['cases'][name], args.mode, args.gpu),
                         allow_nan=False), flush=True)
    if args.mode == 'frequency' and not args.case:
        print(json.dumps(compare_scaled(data), allow_nan=False))


if __name__ == '__main__':
    main()
