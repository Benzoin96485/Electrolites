"""Native ORCA 7 Cartesian quadrupoles, mixed field stencils and gradients."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_electric_orca as electric

DATA = Path(__file__).with_name('data')/'gfn_qfield_orca7.json'
COMPONENTS = ('X', 'Y', 'Z', 'XX', 'YY', 'ZZ', 'XY', 'XZ', 'YZ')
I = [0, 1, 2, 0, 0, 1]
J = [0, 1, 2, 1, 2, 2]
OFFSETS = electric.pv.OFFSETS
ORIGIN = (.21, -.60, 1.30)
MIXED = np.array([.00043, -.00027, .00018, .00012, -.00036, .00007, .00017, -.00011, .00031])
DX = .0005


@dataclass(frozen=True)
class Series:
    base: str
    origin: tuple = ORIGIN
    mixed: bool = False
    gradient: bool = False
    h: float = .00025
    tight: bool = False

    @property
    def system(self):
        return electric.SERIES[self.base]

    def field(self, step):
        if step in ('grad', 'mixed'):
            return MIXED.copy()
        vec = MIXED.copy() if self.mixed else np.zeros(9)
        if step not in ('zero', 'polar', 'dq', 'qq'):
            vec[COMPONENTS.index(step[:-2])] += int(step[-2:])*self.h
        return vec

    def deck(self, step):
        field = self.field(step)
        inp = self.system.deck('zero').split('%elprop')[0]
        if self.tight:
            inp = inp.replace('TolE 1e-12 TolMaxP 1e-8 TolRMSP 1e-9',
                              'TolE 1e-13 TolMaxP 1e-10 TolRMSP 1e-11')
            inp += '%method Z_Tol 1e-10 end\n'
        origin = ','.join(f'{x:g}' for x in self.origin)
        if step == 'grad':
            inp += f'%numgrad CentralDiff true DX {DX} end\n'
        else:
            inp = inp.replace('EnGrad', 'SP')
        options = []
        for label, v in [('EField', field[:3]), ('QField', field[3:])]:
            if v.any():
                options.append(label+' '+','.join(f'{x:.8f}' for x in v))
        if options:
            options.append('EFieldOrigin '+origin)
            inp = inp.replace('%scf ', '%scf '+' '.join(options)+' ')
        polar = {'polar': ' Polar true PolarDipQuad true PolarQuadQuad true',
                 'dq': ' PolarDipQuad true', 'qq': ' PolarQuadQuad true'}.get(step, '')
        inp += f'%elprop Dipole true Quadrupole true{polar} Origin {origin} end\n'
        q, mult, geom = self.system.geometry
        return inp+f'* xyz {q} {mult}\n'+geom.replace(';', '\n')+'\n*\n'


SERIES = {
    'gfn1-lab': Series('GFN1/water/gas/300', origin=(0., 0., 0.)),
    'gfn2-lab': Series('GFN2/water/gas/300', origin=(0., 0., 0.)),
    'gfn1': Series('GFN1/water/gas/300', gradient=True),
    'gfn2': Series('GFN2/water/gas/300', gradient=True),
    'regular': Series('GFN2/water/regular/300'),
    'hot': Series('GFN2/water/gas/12000'),
    'alpb1': Series('GFN1/water/alpb/300'),
    'alpb2': Series('GFN2/water/alpb/300', gradient=True),
    'mixed': Series('GFN2/water/gas/300', mixed=True),
    'nonlinear': Series('GFN1/water/joint/300', mixed=True, gradient=True),
    'cation': Series('GFN1/ammonium/iefpcm/300', gradient=True),
    'anion': Series('GFN2/formate/cpcm/300', gradient=True),
    'sp1': Series('spGFN1/oh/lpb/1500', gradient=True),
    'sp2': Series('spGFN2/oh/slic/1500', gradient=True),
    'spin': Series('spGFN2/oh/gas/1500'),
    'metal': Series('GFN2/fecl2/gas/5000', h=.00004),
    'gfn2-tight': Series('GFN2/water/gas/300', tight=True),
    'hot-tight': Series('GFN2/water/gas/12000', tight=True),
    'metal-tight': Series('GFN2/fecl2/gas/5000', h=.00002, tight=True),
    'spin-tight': Series('spGFN2/oh/gas/1500', h=.00006, tight=True),
    'slic-tight': Series('spGFN2/oh/slic/1500', h=.00006, tight=True),
}
AXIAL = [c+f'{i:+d}' for c in COMPONENTS for i in OFFSETS]
CASES = {key+'/'+step: (s, step) for key, s in SERIES.items()
         for step in ['zero', *AXIAL]+([] if s.mixed else ['mixed'])
         +(['grad'] if s.gradient else [])
         +(['dq', 'qq'] if not s.mixed else [])
         +(['polar'] if key in ('gfn1', 'gfn2') else [])}
META = dict(program='ORCA 7.0.0', moist=electric.META['moist'], components=list(COMPONENTS),
            geometry_step=DX, field_steps={key: s.h for key, s in SERIES.items()},
            units=dict(energy='Eh', dipole='e bohr', quadrupole='e bohr^2',
                       origin='angstrom', geometry_step='bohr', gradient='Eh/bohr', field_steps='au'))


def _array(prop, key, n):
    marker = '&'+key+' '
    if prop.count(marker) != 1:
        raise ValueError(f'missing or repeated {key}')
    block = prop.split(marker)[1].splitlines()[3:n+3]
    rows = [line.split() for line in block]
    if (len(rows) != n or any(len(row) != 2 or row[0] != str(i) for i, row in enumerate(rows))):
        raise ValueError(f'invalid {key} table')
    values = np.array([row[1] for row in rows], float)
    if not np.isfinite(values).all():
        raise ValueError(f'nonfinite {key}')
    return values


def _properties(path, text):
    prop = (path/'calc.property.txt').read_text()
    energy, = re.findall(r'&FinalEnergy \[&Type "Double"\]\s+(\S+)', prop)
    energy = float(energy)
    printed, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
    if not np.isfinite(energy) or abs(float(printed)-energy) > 1.e-11:
        raise ValueError(f'inconsistent total energy in {path}')
    moments = []
    nuclear = []
    for name, size, label in [('dipole', 3, r'Total Dipole Moment\s*:'),
                              ('quad', 6, 'TOT')]:
        total = _array(prop, name+'Total', size)
        n = _array(prop, name+'NucContrib', size)
        e = _array(prop, name+'ElecContrib', size)
        values, = re.findall(r'^\s*'+label+r'\s+'+r'\s+'.join([r'(\S+)']*size), text, re.M)
        if (np.max(abs(total-n-e)) > 2.e-11
                or np.max(abs(total-np.array(values, float))) > 6.e-10):
            raise ValueError(f'inconsistent {name} in {path}')
        moments.extend(total)
        nuclear.extend(n)
    return dict(energy=energy, moments=moments, nuclear=nuclear)


def _fields(key, text, s, step):
    field = s.field(step)
    origin = np.array(s.origin)/electric.gf.BOHR
    # Numerical gradient outputs repeat the central field for each displacement.
    center = text.split('ORCA NUMERICAL GRADIENT')[0]
    for label, values in [('An Electric Field will be added:', field[:3]),
                          ('A quadrupole field will be added', field[3:])]:
        if center.count(label) != int(values.any()):
            raise ValueError(f'unexpected field activation at {key}')
        if values.any():
            block = center.split(label)[1].split('... done')[0]
            if np.max(abs(electric._triplet(block, 'origin:')-origin)) > 6.e-7:
                raise ValueError(f'incorrect gauge origin at {key}')
            body = block.split('origin:')[0]
            vec = np.array(body.replace('components:', '').split()[:len(values)], float)
            if vec.shape != values.shape or np.max(abs(vec-values)) > 1.e-12:
                raise ValueError(f'incorrect field at {key}')
    o = electric._triplet(text, r'Position of electric origin\s+\.\.\.(?!\s*\()')
    if np.max(abs(o-origin)) > 6.e-7:
        raise ValueError(f'incorrect moment origin at {key}')


def _failure(s, step):
    if step == 'polar':
        return electric.FAILED, 11 if s.system.method == 'GFN1' else 6
    if step in ('dq', 'qq'):
        if s.system.moist:
            return electric.BLOCKED, 55
        if s.system.base.spin:
            return electric.FAILED, 0
    return None


def _record(folder, key, exe):
    from benchmarks.multipole import _tensor
    s, step = CASES[key]
    path, inp = folder/key, s.deck(step)
    if exe is not None:
        electric._execute(path, exe, inp)
    code = int((path/'returncode').read_text())
    text = electric._input(path, inp)
    failed = _failure(s, step)
    if failed:
        message, status = failed
        if (code != status or message not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'STATIC POLARIZABILITY TENSOR' in text
                or ('FINAL SINGLE POINT ENERGY' in text) != (message == electric.FAILED)
                or not code and 'ERROR: CopyBlock failed' not in text):
            raise ValueError(f'unexpected response failure at {key} (status {code})')
        return key, dict(input=inp, error=message, returncode=code)
    system = s.system
    special = system.model in ('gas', 'alpb')
    if (code or 'ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('Setting regular ORCA SCF and ShellPairData' in text) != system.moist
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(system.base.gfn)+r'-xTB\b', text)):
        raise ValueError(f'unexpected native SCF at {key} (status {code})')
    if system.moist:
        label = {'iefpcm': 'IEF-PCM', 'joint': 'SLIC + PV + GOSTSHYP'}.get(
            system.model, system.model.upper())
        if 'Components used: SVDW-DROP CAVITY, '+label not in text or META['moist'] not in text:
            raise ValueError(f'unexpected MOIST model at {key}')
    _fields(key, text, s, step)
    row = dict(input=inp, **_properties(path, text))
    if step in ('dq', 'qq'):
        if 'CP-SCF equations solved' not in text:
            raise ValueError(f'missing CP-SCF solution at {key}')
        label = 'Dipole/Quadrupole' if step == 'dq' else 'Quadrupole/Quadrupole'
        shape = (3, 6) if step == 'dq' else (6, 6)
        done = re.findall(r'\|\|err\|\|_max\s*=\s*(\S+).*?(\d+)/\s*(\d+) done', text)
        if not done or done[-1][1:] != (str(shape[0]),)*2:
            raise ValueError(f'incomplete CP-SCF solution at {key}')
        row['cp_residual'] = float(done[-1][0])
        row['tensor'] = _tensor(text, label, shape).tolist()
        row['traceless'] = _tensor(text, label, shape, traceless=True).tolist()
    if step == 'grad':
        tokens = ('Analytic gradient is not available for quadrupolar fields',
                  'CARTESIAN GRADIENT (NUMERICAL)')
        if (not all(t in text for t in tokens)
                or float(re.search(r'Numerical increment\s+\.\.\. (\S+) bohr', text)[1]) != DX
                or not re.search(r'Central differences\s+\.\.\. used', text)
                or not re.search(r'Translation invariance\s+\.\.\. not used', text)):
            raise ValueError(f'invalid numerical gradient at {key}')
        geometry = system.geometry
        parsed = electric.gf._parse(path, text, system.name, geometry=geometry)
        row['gradient'] = parsed['gradient']
    return key, row


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or rows.keys() != CASES.keys():
        raise ValueError('inconsistent GFN QField archive')
    cores = {'O': 6, 'H': 1, 'Fe': 8, 'Cl': 7, 'C': 4, 'N': 5}
    for key, (s, step) in CASES.items():
        row = rows[key]
        if row['input'] != s.deck(step):
            raise ValueError(f'inconsistent QField deck at {key}')
        failed = _failure(s, step)
        if failed:
            if row != dict(input=s.deck(step), error=failed[0], returncode=failed[1]):
                raise ValueError(f'inconsistent QField error at {key}')
            continue
        atoms, xyz = electric.pv._coords(s.system.geometry)
        x = xyz-np.array(s.origin)/electric.gf.BOHR
        nuclear = np.array([cores[symbol] for symbol in atoms])@np.c_[x, x[:, I]*x[:, J]]
        values = np.array(row['moments'])
        if (values.shape != (9,) or np.shape(row['nuclear']) != (9,)
                or not np.isfinite(np.r_[row['energy'], values, row['nuclear']]).all()
                or np.max(abs(row['nuclear']-nuclear)) > 2.e-6):
            raise ValueError(f'inconsistent valence moments at {key}')
        if ('tensor' in row) != (step in ('dq', 'qq')) or ('gradient' in row) != (step == 'grad'):
            raise ValueError(f'unexpected response or gradient at {key}')
        if step in ('dq', 'qq'):
            if not (0 <= row['cp_residual'] < (1.e-10 if s.tight else 2.e-5)):
                raise ValueError(f'invalid CP-SCF residual at {key}')
            for name in ('tensor', 'traceless'):
                a = np.array(row[name])
                if a.shape != ((3, 6) if step == 'dq' else (6, 6)) or not np.isfinite(a).all():
                    raise ValueError(f'invalid {name} at {key}')
        if step == 'grad':
            if np.shape(row['gradient']) != xyz.shape or not np.isfinite(row['gradient']).all():
                raise ValueError(f'invalid gradient at {key}')
        if step in ('dq', 'qq', 'grad'):
            ref = 'mixed' if step == 'grad' and not s.mixed else 'zero'
            base = rows[key.rsplit('/', 1)[0]+'/'+ref]
            if (abs(row['energy']-base['energy']) > 2.e-9
                    or np.max(abs(values-base['moments'])) > 2.e-7):
                raise ValueError(f'property affected the SCF at {key}')
    return data


def generate(folder, exe=None, workers=1):
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty folder for new native calculations')
    with ThreadPoolExecutor(workers) as pool:
        rows = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return _validate(dict(meta=META, rows=rows))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def stencil(data, key):
    """Negative energy gradient, diagonal negative Hessian and full moment Jacobian."""
    rows = data['rows']
    h = SERIES[key].h
    center = rows[key+'/zero']['energy']
    m, diag, alpha = [], [], []
    for axis in COMPONENTS:
        points = [rows[key+f'/{axis}{k:+d}'] for k in OFFSETS]
        a, b, c, d = [p['energy']-center for p in points]
        m.append(-(a-8*b+8*c-d)/(12*h))
        diag.append((a-16*b-16*c+d)/(12*h*h))
        a, b, c, d = [np.array(p['moments']) for p in points]
        alpha.append((a-8*b+8*c-d)/(12*h))
    return np.array(m), np.array(diag), np.array(alpha).T


def compare(key, data, device='cpu'):
    """Compare all nine moments, field and nuclear derivatives and native tensors."""
    from electrolites.gfn import GFN
    s, rows = SERIES[key], data['rows']
    case = s.system
    mol = electric.pv.molecule(case.geometry)
    options = dict(device=device, field_origin=np.array(s.origin)/electric.gf.BOHR,
                   **case.base.settings())

    def run(field):
        if field.any():
            return GFN(mol, case.base.gfn, field=field[:3], qfield=field[3:], **options).run()
        return GFN(mol, case.base.gfn, **options).run()

    mf = run(s.field('zero'))
    response = mf.electric_response(quadrupole=True, tol=1.e-10)
    a = response.polarizability
    m = np.r_[response.dipole, response.quadrupole]
    base = rows[key+'/zero']
    moments, diag, tensor = stencil(data, key)
    out = dict(name=key, device=device, energy=mf.e_tot-base['energy'],
               moments=abs(m-base['moments']).max(), d_energy=abs(m-moments).max(),
               d2_energy=abs(a.diagonal()-diag).max(), jacobian=abs(a-tensor).max(),
               dq=abs(a[:3, 3:]-tensor[:3, 3:]).max(), qd=abs(a[3:, :3]-tensor[3:, :3]).max(),
               qq=abs(a[3:, 3:]-tensor[3:, 3:]).max(), symmetry=response.reciprocity_error,
               residual=response.residuals.max(), curvature=response.lowest_curvature)
    test = mf if s.mixed else run(MIXED)
    v = test.moments()
    mixed = base if s.mixed else rows[key+'/mixed']
    out.update(mixed_energy=test.e_tot-mixed['energy'],
               mixed_moments=abs(np.r_[v['dipole'], v['quadrupole']]-mixed['moments']).max())
    if s.gradient:
        native = rows[key+'/grad']
        out['gradient'] = abs(test.gradient()-native['gradient']).max()
    if not s.mixed:
        frozen = (mf.electric_response(quadrupole=True, freeze_solvent=True)
                  if case.model == 'alpb' else None)
        for step, name in [('dq', 'dipole_quadrupole'), ('qq', 'quadrupole_quadrupole')]:
            row = rows[key+'/'+step]
            if 'error' in row:
                out[step+'_error'] = row['error']
                continue
            for prefix, label in [('', 'tensor'), ('traceless_', 'traceless')]:
                out['native_'+prefix+step] = abs(getattr(response, prefix+name)-row[label]).max()
                if frozen is not None:
                    out['frozen_'+prefix+step] = abs(getattr(frozen, prefix+name)-row[label]).max()
    return out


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
        args.write.write_text(payload.replace('},"', '},\n"')+'\n')
        return
    for key in args.case or SERIES:
        print(json.dumps(compare(key, data, args.device), allow_nan=False))


if __name__ == '__main__':
    main()
