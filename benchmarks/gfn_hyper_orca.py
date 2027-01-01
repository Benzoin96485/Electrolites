"""Independent static GFN beta from native ORCA 7 dipoles and free energies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_qfield_orca as qf

electric = qf.electric
DATA = Path(__file__).with_name('data')/'gfn_hyper_orca7.json'
AXES = dict(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1),
            xy=(1, 1, 0), xm=(1, -1, 0), xz=(1, 0, 1), xn=(1, 0, -1),
            yz=(0, 1, 1), yn=(0, 1, -1), xyz=(1, 1, 1))
OFFSETS = (-3, -2, -1, 1, 2, 3)
PROPERTIES = 'ORCA finished by error termination in PROPERTIES'
CONTROLS = ('hyper', 'both')


@dataclass(frozen=True)
class Series(qf.Series):
    h: float = .002
    tight: bool = True

    def field(self, step):
        vec = qf.MIXED.copy() if self.mixed else np.zeros(9)
        if step != 'zero' and step not in CONTROLS:
            vec[:3] += int(step[-2:])*self.h*np.array(AXES[step[:-2]])
        return vec

    def deck(self, step):
        inp = super().deck(step)
        if step in CONTROLS:
            flag = 'Hyperpol true'+(' Polar true' if step == 'both' else '')
            return inp.replace('Quadrupole true', flag)
        return inp


SERIES = {
    'gfn1': Series('GFN1/water/gas/300'),
    'gfn2': Series('GFN2/water/gas/300'),
    'gfn2-fine': Series('GFN2/water/gas/300', h=.001),
    'regular': Series('GFN2/water/regular/300'),
    'mixed': Series('GFN2/water/gas/300', mixed=True),
    'hot': Series('GFN2/water/gas/12000'),
    'alpb1': Series('GFN1/water/alpb/300'),
    'alpb2': Series('GFN2/water/alpb/300'),
    'gost': Series('GFN2/water/gostshyp/300'),
    'nonlinear': Series('GFN1/water/joint/300', mixed=True),
    'joint': Series('GFN2/water/joint/300'),
    'cation': Series('GFN1/ammonium/iefpcm/300'),
    'anion': Series('GFN2/formate/cpcm/300', h=.001),
    'sp1': Series('spGFN1/oh/lpb/1500', h=.0004),
    'sp2': Series('spGFN2/oh/slic/1500', h=.0004),
    'spin': Series('spGFN2/oh/gas/1500', h=.0004),
    'metal': Series('GFN2/fecl2/gas/5000', h=.0001),
    'metal-fine': Series('GFN2/fecl2/gas/5000', h=.00005),
    'metal-wide': Series('GFN2/fecl2/gas/5000', h=.0004),
    'metal-broad': Series('GFN2/fecl2/gas/5000', h=.0008),
    'anion-wide': Series('GFN2/formate/cpcm/300', h=.002),
}
STEPS = [axis+f'{n:+d}' for axis in AXES for n in OFFSETS]
CASES = {key+'/'+step: (s, step) for key, s in SERIES.items()
         for step in ['zero', *STEPS]+([] if s.mixed or '-' in key else list(CONTROLS))}
META = dict(program=qf.META['program'], moist=qf.META['moist'],
            axes={name: list(x) for name, x in AXES.items()},
            field_steps={key: s.h for key, s in SERIES.items()}, units=qf.META['units'])


def _failure(s):
    if s.system.moist:
        return dict(error=electric.BLOCKED, returncode=55)
    if s.system.base.spin:
        return dict(error=electric.FAILED, diagnostic='ERROR: CopyBlock failed', returncode=0)
    return dict(error=PROPERTIES, diagnostic='Filename: calc.grid.tmp', returncode=0)


def _record(folder, key, exe):
    s, step = CASES[key]
    path, inp = folder/key, s.deck(step)
    if exe is not None:
        electric._execute(path, exe, inp)
    code = int((path/'returncode').read_text())
    text = electric._input(path, inp)
    if step in CONTROLS:
        failed = _failure(s)
        if (code != failed['returncode'] or failed['error'] not in text
                or failed.get('diagnostic', '') not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'STATIC HYPERPOLARIZABILITY TENSOR' in text
                or ('FINAL SINGLE POINT ENERGY' in text) == s.system.moist
                or ('CP-SCF equations solved' in text) != (failed['error'] == PROPERTIES)):
            raise ValueError(f'unexpected Hyperpol result at {key} (status {code})')
        return key, dict(input=inp, **failed)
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
    qf._fields(key, text, s, step)
    row = qf._properties(path, text)
    return key, dict(input=inp, energy=row['energy'], dipole=row['moments'][:3],
                     nuclear=row['nuclear'][:3])


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or rows.keys() != CASES.keys():
        raise ValueError('inconsistent GFN Hyperpol archive')
    cores = {'O': 6, 'H': 1, 'Fe': 8, 'Cl': 7, 'C': 4, 'N': 5}
    for key, (s, step) in CASES.items():
        row = rows[key]
        if row['input'] != s.deck(step):
            raise ValueError(f'inconsistent Hyperpol input at {key}')
        if step in CONTROLS:
            if row != dict(input=s.deck(step), **_failure(s)):
                raise ValueError(f'inconsistent Hyperpol failure at {key}')
            continue
        atoms, xyz = electric.pv._coords(s.system.geometry)
        x = xyz-np.array(s.origin)/electric.gf.BOHR
        nuclear = np.array([cores[symbol] for symbol in atoms])@x
        if (row.keys() != {'input', 'energy', 'dipole', 'nuclear'}
                or np.shape(row['dipole']) != (3,) or np.shape(row['nuclear']) != (3,)
                or not np.isfinite(np.r_[row['energy'], row['dipole'], row['nuclear']]).all()
                or np.max(abs(row['nuclear']-nuclear)) > 5.e-7):
            raise ValueError(f'inconsistent center or displaced data at {key}')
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
    """Return d²μ/dF² and independent directional -d³A/dF³ checks."""
    rows = data['rows']
    h = SERIES[key].h
    zero = rows[key+'/zero']
    dipole = np.array(zero['dipole'])
    d2, d3 = {}, []
    for axis in AXES:
        points = [rows[key+f'/{axis}{k:+d}'] for k in OFFSETS]
        v = np.array([row['dipole'] for row in points])-dipole
        e = np.array([row['energy'] for row in points])-zero['energy']
        d2[axis] = np.array([2, -27, 270, 270, -27, 2])@v/(180*h**2)
        d3.append(np.array([-1, 8, -13, 13, -8, 1])@e/(8*h**3))
    beta = np.empty((3, 3, 3))
    for i, axis in enumerate('xyz'):
        beta[:, i, i] = d2[axis]
    for i, j, plus, minus in [(0, 1, 'xy', 'xm'), (0, 2, 'xz', 'xn'), (1, 2, 'yz', 'yn')]:
        beta[:, i, j] = beta[:, j, i] = (d2[plus]-d2[minus])/4
    return beta, np.array(d3), np.array(list(d2.values()))


def compare(key, data, device='cpu'):
    """Check all 27 Cartesian components and ten directional contractions."""
    from electrolites import gfn_hyper
    from electrolites.gfn import GFN
    s = SERIES[key]
    case = s.system
    mol = electric.pv.molecule(case.geometry)
    options = case.base.settings()
    if s.mixed:
        options.update(field=qf.MIXED[:3], qfield=qf.MIXED[3:])
    mf = GFN(mol, case.base.gfn, field_origin=np.array(s.origin)/electric.gf.BOHR,
             device=device, **options).run()
    response = gfn_hyper.analyze(mf)
    beta = response.beta
    base = data['rows'][key+'/zero']
    ref, d3, d2 = stencil(data, key)
    fields = np.array(list(AXES.values()))
    along = np.einsum('ijk,nj,nk->ni', beta, fields, fields)
    out = dict(name=key, device=device, energy=mf.e_tot-base['energy'],
               dipole=abs(mf.dipole()-base['dipole']).max(), beta=abs(beta).max(),
               d2_dipole=abs(beta-ref).max(), directional=abs(along-d2).max(),
               d3_energy=abs(np.einsum('ni,ni->n', along, fields)-d3).max(),
               symmetry=response.permutation_error, residual=response.residuals.max(),
               curvature=response.lowest_curvature, interaction=abs(response.interaction).max())
    if case.model == 'alpb':
        frozen = mf.hyperpolarizability(freeze_solvent=True)
        out['frozen'] = abs(frozen-ref).max()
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
