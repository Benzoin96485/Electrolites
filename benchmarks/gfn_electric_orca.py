"""Native ORCA 7 electric fields, dipole stencils and Polar 1 controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_moist_fod_orca as thermal, gfn_parameters as gf
from benchmarks.gfn_moist_orca import pv

DATA = Path(__file__).with_name('data')/'gfn_electric_orca7.json'
SHIFT = (1.5, -2., .7)
AXES = 'xyz'
BLOCKED = 'Error (ORCA/MOIST): analytical electric response properties'
FAILED = 'ORCA finished by error termination in SCF RESPONSE'


@dataclass(frozen=True)
class Series:
    method: str
    name: str
    model: str
    temperature: int = 300
    h: float = .001
    tight: bool = False

    @property
    def base(self):
        name = self.name if self.name in gf.MOLECULES else 'water'
        model = 'gas' if self.model == 'regular' else self.model
        return thermal.Case(self.method, name, self.temperature, model, fod=False)

    @property
    def geometry(self):
        if self.name in gf.MOLECULES:
            return gf.MOLECULES[self.name]
        return pv.SYSTEMS[self.name]

    @property
    def origin(self):
        return SHIFT if self.geometry[0] else (0., 0., 0.)

    @property
    def moist(self):
        return self.model not in ('gas', 'regular', 'alpb')

    @property
    def polar_error(self):
        if self.moist:
            return BLOCKED
        if self.base.spin or (self.method == 'GFN1' and self.temperature == 12000):
            return FAILED
        return None

    def field(self, step):
        if step in ('zero', 'polar'):
            return np.zeros(3)
        if step == 'lab':
            step = 'y+1'
        return np.eye(3)[AXES.index(step[0])]*int(step[1:])*self.h

    def deck(self, step):
        inp = self.base.deck().split('* xyz')[0]
        if self.tight:
            inp = inp.replace('TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9',
                              'TolE 1e-13 TolMaxP 1e-10 TolRMSP 1e-11')
        if self.model == 'regular':
            inp = inp.replace('%scf ', '%scf UseXTBMixer false ')
        origin = '0,0,0' if step == 'lab' else ','.join(f'{x:g}' for x in self.origin)
        if step not in ('zero', 'polar'):
            field = ','.join(f'{x:.8f}' for x in self.field(step))
            inp = inp.replace('%scf ', f'%scf EField {field} EFieldOrigin {origin} ')
        option = 'Polar 1' if step == 'polar' else 'Dipole true'
        q, mult, geom = self.geometry
        return (inp+f'%elprop {option} Origin {origin} end\n* xyz {q} {mult}\n'
                +geom.replace(';', '\n')+'\n*\n')


def series():
    for level in (1, 2):
        method = f'GFN{level}'
        for model in (*thermal.MODELS, 'regular'):
            yield Series(method, 'water', model)
        yield Series(method, 'water', 'gas', 12000)
    yield Series('GFN1', 'ammonium', 'iefpcm')
    yield Series('GFN2', 'formate', 'cpcm')
    yield Series('spGFN2', 'cuhp', 'gas', h=.0003)
    yield Series('spGFN2', 'oh', 'gas', 1500)
    yield Series('spGFN1', 'oh', 'lpb', 1500)
    yield Series('spGFN2', 'oh', 'slic', 1500)
    yield Series('GFN2', 'fecl2', 'gas', 5000, .00015)
    yield Series('spGFN1', 'fecl2', 'alpb', 5000, .00015)
    yield Series('spGFN2', 'fecl2', 'joint', 5000, .00015)


SERIES = {f'{s.method}/{s.name}/{s.model}/{s.temperature}': s for s in series()}
SERIES['spGFN2/cuhp/gas/300/fine'] = Series('spGFN2', 'cuhp', 'gas', h=.00006, tight=True)
SERIES['spGFN2/fecl2/joint/5000/tight'] = Series('spGFN2', 'fecl2', 'joint', 5000, .00015, True)
STEPS = [a+f'{k:+d}' for a in AXES for k in pv.OFFSETS]
CASES = {key+'/'+step: (s, step) for key, s in SERIES.items()
         for step in ['zero', 'polar', *STEPS]+(['lab'] if s.geometry[0] else [])}
META = dict(program=pv.META['program'], moist=pv.META['moist'],
            steps={key: s.h for key, s in SERIES.items()},
            units=dict(energy='Eh', gradient='Eh/bohr', field='au', geometry='angstrom',
                       origin='angstrom', dipole='e bohr', polarizability='au', temperature='K'))


def external_deck(gfn, field):
    q, mult, geom = gf.MOLECULES['water']
    option = '%scf EField 0,.001,0 EFieldOrigin 0,0,0 end\n' if field else ''
    keyword = 'GFN-xTB' if gfn == 1 else 'GFN2-xTB'
    return (f'! {keyword} EnGrad NoSym NoAutoStart\n'
            +option+f'* xyz {q} {mult}\n'+geom.replace(';', '\n')+'\n*\n')


EXTERNAL = {f'external/GFN{level}/{kind}': external_deck(level, kind == 'field')
            for level in (1, 2) for kind in ('zero', 'field')}


def _execute(path, exe, inp):
    import subprocess
    path.mkdir(parents=True)
    try:
        gf._invoke(path, exe, inp)
    except subprocess.CalledProcessError as error:
        code = error.returncode
    else:
        code = 0
    (path/'returncode').write_text(str(code)+'\n')
    return code


def _input(path, inp):
    text = (path/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in text or (path/'calc.inp').read_text() != inp
            or '\n'.join(echo).rstrip() != inp.rstrip()):
        raise ValueError(f'inconsistent native input at {path}')
    return text


def _triplet(text, label):
    rows = re.findall(r'^\s*'+label+r'\s+(\S+)\s+(\S+)\s+(\S+)', text, re.M)
    if not rows or len(set(rows)) != 1 or (len(rows) != 1 and not label.startswith('Position')):
        raise ValueError(f'missing or duplicate {label}')
    values = np.array(rows[0], float)
    if not np.isfinite(values).all():
        raise ValueError(f'invalid {label}')
    return values


def _record(folder, key, exe):
    s, step = CASES[key]
    inp = s.deck(step)
    path = folder/key
    if exe is not None:
        _execute(path, exe, inp)
    text = _input(path, inp)
    row = dict(input=inp)
    if step == 'polar' and s.polar_error:
        code = int((path/'returncode').read_text())
        if (code != (55 if s.moist else 0) or s.polar_error not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'STATIC POLARIZABILITY TENSOR' in text
                or ('FINAL SINGLE POINT ENERGY' in text) == s.moist
                or not s.moist and 'ERROR: CopyBlock failed' not in text):
            raise ValueError(f'unexpected Polar 1 failure at {key}')
        return key, dict(row, error=s.polar_error, returncode=code)
    special = s.model in ('gas', 'alpb')
    if ('ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('Setting regular ORCA SCF and ShellPairData' in text) != s.moist
            or ('ALPB gradient' in text) != (s.model == 'alpb')
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(s.base.gfn)+r'-xTB\b', text)):
        raise ValueError(f'unexpected native SCF at {key}')
    if s.moist:
        label = {'iefpcm': 'IEF-PCM', 'ssvpe': 'SS(V)PE', 'dpcm-original': 'DPCM (ORIGINAL)',
                 'nle': 'NONLOCAL', 'joint': 'SLIC + PV + GOSTSHYP'}.get(s.model, s.model.upper())
        if 'Components used: SVDW-DROP CAVITY, '+label not in text or pv.META['moist'] not in text:
            raise ValueError(f'unexpected MOIST model at {key}')
    f = s.field(step)
    o = np.zeros(3) if step == 'lab' else np.array(s.origin)/gf.BOHR
    if ('An Electric Field will be added:' in text) != bool(f.any()):
        raise ValueError(f'field activation differs at {key}')
    if f.any():
        if (np.max(abs(_triplet(text, 'An Electric Field will be added:')-f)) > 1.e-14
                or np.max(abs(_triplet(text, 'origin:')-o)) > 6.e-7):
            raise ValueError(f'field or gauge origin mismatch at {key}')
    origin = _triplet(text, r'Position of electric origin\s+\.\.\.(?!\s*\()')
    nuclear = _triplet(text, r'Nuclear contribution\s*:')
    electronic = _triplet(text, 'Electronic contribution:')
    mu = _triplet(text, r'Total Dipole Moment\s*:')
    if np.max(abs(origin-o)) > 6.e-7 or np.max(abs(nuclear+electronic-mu)) > 1.5e-9:
        raise ValueError(f'inconsistent dipole at {key}')
    parsed = gf._parse(path, text, s.name, geometry=s.geometry)
    row.update(energy=parsed['energy'], gradient=parsed['gradient'],
               dipole=mu.tolist(), nuclear=nuclear.tolist())
    marker = 'STATIC POLARIZABILITY TENSOR (Dipole/Dipole)'
    if text.count(marker) != int(step == 'polar'):
        raise ValueError(f'unexpected polarizability block at {key}')
    if step == 'polar':
        tensor = text.split(marker)[1].split('The raw Cartesian tensor (atomic units):')[1]
        row['polar'] = [list(map(float, x.split())) for x in tensor.strip().splitlines()[:3]]
    return key, row


def stencil(data, key):
    """Fourth-order derivatives of native free energies and dipoles."""
    rows = data['rows']
    h = SERIES[key].h
    center = rows[key+'/zero']['energy']
    mu, diag, alpha = [], [], []
    for axis in AXES:
        points = [rows[key+f'/{axis}{k:+d}'] for k in pv.OFFSETS]
        # Subtract the common center before differencing.
        a, b, c, d = [p['energy']-center for p in points]
        mu.append(-(a-8*b+8*c-d)/(12*h))
        diag.append(-(-a+16*b+16*c-d)/(12*h*h))
        a, b, c, d = [np.array(p['dipole']) for p in points]
        alpha.append((a-8*b+8*c-d)/(12*h))
    return np.array(mu), np.array(diag), np.array(alpha).T


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or rows.keys() != CASES.keys():
        raise ValueError('inconsistent native GFN electric archive')
    controls = data['controls']
    if controls.keys() != EXTERNAL.keys() | DISPLACED.keys():
        raise ValueError('inconsistent GFN displacement or external controls')
    for key, row in controls.items():
        expected = EXTERNAL[key] if key in EXTERNAL else DISPLACED[key][0]
        if row['input'] != expected:
            raise ValueError(f'inconsistent control deck at {key}')
        if key.endswith('/field'):
            if row != dict(input=expected, error=EXTERNAL_FAILURE, returncode=55):
                raise ValueError(f'inconsistent external failure at {key}')
        elif not np.isfinite(row['energy']) or (key in EXTERNAL and row['returncode']):
            raise ValueError(f'inconsistent control at {key}')
    core = {'H': 1, 'C': 4, 'O': 6, 'N': 5, 'Fe': 8, 'Cl': 7, 'Cu': 11}
    for key, (s, step) in CASES.items():
        row = rows[key]
        if row['input'] != s.deck(step):
            raise ValueError(f'inconsistent native deck at {key}')
        if step == 'polar' and s.polar_error:
            if (set(row) != {'input', 'error', 'returncode'} or row['error'] != s.polar_error
                    or row['returncode'] != (55 if s.moist else 0)):
                raise ValueError(f'inconsistent Polar 1 failure at {key}')
            continue
        symbols, xyz = pv._coords(s.geometry)
        o = np.zeros(3) if step == 'lab' else np.array(s.origin)/gf.BOHR
        nuclear = np.array([core[symbol] for symbol in symbols])@(xyz-o)
        grad = np.array(row['gradient'])
        mu = np.array(row['dipole'])
        if (grad.shape != xyz.shape or mu.shape != (3,) or np.shape(row['nuclear']) != (3,)
                or not np.isfinite(np.r_[row['energy'], grad.ravel(), mu, row['nuclear']]).all()
                or np.max(abs(row['nuclear']-nuclear)) > 3.e-7
                or ('polar' in row) != (step == 'polar')):
            raise ValueError(f'inconsistent field calculation at {key}')
        if step == 'polar':
            tensor = np.array(row['polar'])
            base = rows[key.removesuffix('polar')+'zero']
            if (tensor.shape != (3, 3) or not np.isfinite(tensor).all()
                    or np.max(abs(tensor-tensor.T)) > 1.e-7
                    or abs(row['energy']-base['energy']) > 1.e-10
                    or np.max(abs(mu-base['dipole'])) > 1.e-7):
                raise ValueError(f'inconsistent polarizability control at {key}')
    return data


def compare(key, data, device='cpu'):
    """Compare a native stencil and one direct finite-field calculation."""
    from electrolites.gfn import GFN
    s = SERIES[key]
    mol = pv.molecule(s.geometry)
    options = dict(device=device, field_origin=np.array(s.origin)/gf.BOHR,
                   **s.base.settings())
    rows = data['rows']
    center, polar = rows[key+'/zero'], rows[key+'/polar']
    mf = GFN(mol, s.base.gfn, **options).run()
    response = mf.electric_response()
    mu, diag, tensor = stencil(data, key)
    a = response.polarizability
    out = dict(name=key, device=device, energy=mf.e_tot-center['energy'],
               dipole=abs(mf.dipole()-center['dipole']).max(),
               gradient=abs(mf.gradient()-center['gradient']).max(),
               d_energy=abs(mf.dipole()-mu).max(),
               d2_energy=abs(a.diagonal()-diag).max(), d_dipole=abs(a-tensor).max(),
               symmetry=abs(a-a.T).max(), curvature=response.lowest_curvature,
               residual=response.residuals.max())
    if 'polar' in polar:
        out['polar'] = abs(a-polar['polar']).max()
        if s.model == 'alpb':
            frozen = mf.electric_response(freeze_solvent=True).polarizability
            out['frozen'] = abs(frozen-polar['polar']).max()
    else:
        out['error'] = polar['error']
    reference = rows[key+'/y+1']
    field = s.field('y+1')
    # Follow the same branch in the very soft CuH+ test. The trial
    # density uses only our own SCF and its first derivative.
    dm0 = None
    if s.name == 'cuhp':
        dm0 = mf.make_rdm1()+np.tensordot(field, response.d_density, axes=1)
        options['max_cycle'] = 1200
    test = GFN(mol, s.base.gfn, field=field, **options).run(dm0)
    if key in SCANS:
        derivative = geometry_derivative(data, key)
        out.update(d_geometry=test.gradient()[0, 1]-derivative,
                   engrad=reference['gradient'][0][1]-derivative)
    return dict(out, field_energy=test.e_tot-reference['energy'],
                field_dipole=abs(test.dipole()-reference['dipole']).max(),
                field_gradient=abs(test.gradient()-reference['gradient']).max())


# One Cartesian component from independent energy displacements in a
# nonzero field. The applied origin is fixed while atom 0 moves.
SCANS = ['GFN1/water/gas/300', 'GFN2/water/gas/300', 'GFN2/water/alpb/300',
         'GFN1/water/regular/300', 'GFN1/ammonium/iefpcm/300', 'GFN2/formate/cpcm/300',
         'spGFN2/oh/slic/1500', 'spGFN2/fecl2/joint/5000']
DR = .0008


def scan(key, k):
    s = SERIES[key]
    q, mult, geom = s.geometry
    rows = geom.split(';')
    symbol, x, y, z = rows[0].split()
    rows[0] = f'{symbol} {x} {float(y)+k*DR*gf.BOHR:.14f} {z}'
    inp = s.deck('y+1').split('* xyz')[0]+f'* xyz {q} {mult}\n'+'\n'.join(rows)+'\n*\n'
    return inp, (q, mult, ';'.join(rows))


DISPLACED = {key+f'/dy{k:+d}': scan(key, k) for key in SCANS for k in pv.OFFSETS}


EXTERNAL_FAILURE = 'Electric field contributions are not implemented yet for XTB/GFNFF!'


def _control(folder, key, exe):
    path = folder/key
    if key in EXTERNAL:
        inp = EXTERNAL[key]
        if exe is not None:
            _execute(path, exe, inp)
        code = int((path/'returncode').read_text())
        if key.endswith('/field'):
            # This code path ends before ORCA echoes the input deck.
            text = (path/'calc.out').read_text()
            if (code != 55 or 'Program Version 7.0.0 ' not in text
                    or (path/'calc.inp').read_text() != inp or EXTERNAL_FAILURE not in text
                    or 'ORCA TERMINATED NORMALLY' in text or 'FINAL SINGLE POINT' in text):
                raise ValueError(f'unexpected external failure at {key}')
            return key, dict(input=inp, error=EXTERNAL_FAILURE, returncode=code)
        text = _input(path, inp)
        level = key.split('/')[1][-1]
        if (code or 'ORCA TERMINATED NORMALLY' not in text or 'xtb version 6.8.0' not in text
                or 'otool_xtb ' not in text or not re.search(rf'Hamiltonian\s+GFN{level}-xTB\b', text)):
            raise ValueError(f'unexpected external xTB control at {key}')
        en = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
        return key, dict(input=inp, energy=en, returncode=code)
    inp, geom = DISPLACED[key]
    if exe is not None:
        _execute(path, exe, inp)
    text = _input(path, inp)
    if ('ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or 'An Electric Field will be added:' not in text):
        raise ValueError(f'unexpected displacement calculation at {key}')
    parsed = gf._parse(path, text, SERIES[key.rsplit('/', 1)[0]].name, geometry=geom)
    return key, dict(input=inp, energy=parsed['energy'])


def geometry_derivative(data, key):
    """Derivative with respect to y of atom 0 at F=(0,h,0)."""
    a, b, c, d = [data['controls'][key+f'/dy{k:+d}']['energy'] for k in pv.OFFSETS]
    return (a-8*b+8*c-d)/(12*DR)


def generate(folder, exe=None, workers=1):
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty folder for new native calculations')
    with ThreadPoolExecutor(workers) as pool:
        rows = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
        controls = dict(pool.map(lambda k: _control(folder, k, exe), [*EXTERNAL, *DISPLACED]))
    return _validate(dict(meta=META, rows=rows, controls=controls))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--case', action='append', choices=SERIES)
    args = parser.parse_args()
    if not args.folder and (args.orca or args.write):
        parser.error('--orca and --write require --folder')
    data = generate(args.folder, args.orca, args.workers) if args.folder else read()
    if args.write:
        payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
        args.write.write_text(payload.replace('},{', '},\n{').replace('},"', '},\n"')+'\n')
        return
    for key in args.case or SERIES:
        print(json.dumps(compare(key, data, args.device), allow_nan=False))


if __name__ == '__main__':
    main()
