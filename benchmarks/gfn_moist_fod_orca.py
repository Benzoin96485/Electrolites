"""Native ORCA xTB FOD tables, thermal stencils and matched SCF controls."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import gfn_fod, gfn_moist_orca as pcm, gfn_slic_orca as slic

DATA = Path(__file__).with_name('data')/'gfn_moist_fod_orca7.json'
MODELS = ('gas', 'alpb', 'pv', 'gostshyp', *pcm.METHODS, 'slic', 'joint')
OFFSETS = pcm.pv.OFFSETS


@dataclass(frozen=True)
class Case:
    method: str
    name: str
    temperature: int
    model: str
    fod: bool = True

    @property
    def gfn(self):
        return int(self.method[-1])

    @property
    def spin(self):
        return self.method.startswith('sp')

    @property
    def failed(self):
        return self.gfn == 1 and self.name == 'oh' and self.model == 'alpb'

    @property
    def wet(self):
        if self.model in ('joint', 'slic'):
            return slic.Case(self.gfn, joint=self.model == 'joint')
        if self.model in pcm.METHODS:
            return pcm.Case(self.gfn, self.model)
        return None

    def deck(self):
        inp = gfn_fod.deck(self.method, self.name, self.temperature)
        inp = inp.replace('NoSym', 'NoSym NoAutoStart').replace('MaxIter 300', 'MaxIter 500')
        if not self.fod:
            inp = inp.replace('XTBFOD true', 'XTBFOD false')
        if self.wet is not None:
            source = self.wet.deck()
            option = source.split('PrintMOs ')[1].splitlines()[0]
            for line in source.splitlines():
                if line.startswith('%moist'):
                    inp = inp.replace('* xyz', line+'\n* xyz')
        else:
            option = {'gas': '', 'alpb': 'ALPB(water)', 'pv': 'PV(1GPa)',
                      'gostshyp': 'GOSTSHYP(2GPa)'}[self.model]
        return inp.replace('NoAutoStart', 'NoAutoStart '+option) if option else inp

    def settings(self):
        if self.wet is not None:
            make = slic.settings if self.wet.model == 'slic' else pcm.settings
            kw = make(self.wet)
        else:
            kw = {'gas': {}, 'alpb': dict(solvent='water'), 'pv': dict(pv=1.),
                  'gostshyp': dict(gostshyp=2.)}[self.model]
        kw.update(spin_polarized=self.spin, temperature=self.temperature)
        return kw


def base_cases():
    for i in (1, 2):
        for model in MODELS:
            for name, spin, t in [('oh', True, 1500), ('oh', False, 5000),
                                  ('water', False, 12000),
                                  ('fecl2', True, 5000), ('fecl2', False, 5000)]:
                method = ('sp' if spin else '')+f'GFN{i}'
                yield f'{method}/{name}/{model}', Case(method, name, t, model)


STEPS = {'spGFN2/fecl2/'+model: 75 for model in
         ('gas', 'alpb', 'pv', 'gostshyp', 'cpcm', 'nle', 'slic', 'joint')}
STEPS.update({'GFN1/fecl2/iefpcm': 75, 'GFN2/water/joint': 150,
              'spGFN1/oh/lpb': 30, 'spGFN2/oh/slic': 30})
META = {**pcm.META, 'temperature_steps': STEPS}


def cases():
    base = dict(base_cases())
    yield from base.items()
    for key, h in STEPS.items():
        c = base[key]
        yield key+'/off', replace(c, fod=False)
        for k in OFFSETS:
            yield key+f'/{k:+d}', replace(c, temperature=c.temperature+k*h)


CASES = dict(cases())

# Native reduced-orbital rows use a different real-harmonic order.
LABELS = ('s', 'pz', 'px', 'py', 'dz2', 'dxz', 'dyz', 'dx2y2', 'dxy')
NVAL = {'water': 8, 'oh': 7, 'fecl2': 22}
FAILURE = 'ORCA finished by error termination in Startup'


def _reduced(text, name):
    block = text.split('FOD BASED MULLIKEN REDUCED ORBITAL CHARGES')[1]
    block = block.split('\n\n\n')[0]
    lines = iter(s.strip() for s in block.splitlines() if ':' in s)
    atoms = [s.split()[0] for s in gfn_fod.gf.MOLECULES[name][2].split(';')]
    table = []
    for i, symbol in enumerate(atoms):
        n = {'O': 4, 'H': 1, 'Fe': 9, 'Cl': 9}[symbol]
        row = []
        for j, label in enumerate(LABELS[:n]):
            prefix = fr'{i}\s+{symbol}\s*' if not j else ''
            match = re.fullmatch(prefix+label+r'\s*:\s*([-\d.]+)(?:\s+[spd]\s*:\s*[-\d.]+)?',
                                 next(lines, ''))
            if not match:
                raise ValueError(f'bad reduced FOD row for {symbol}{i} {label}')
            row.append(float(match[1]))
        table.append(row+[0.]*(len(LABELS)-n))
    if next(lines, None) is not None:
        raise ValueError(f'extra reduced FOD rows for {name}')
    return table


def _record(folder, key, exe):
    c, path = CASES[key], folder/key
    inp = c.deck()
    if exe is not None:
        path.mkdir(parents=True, exist_ok=True)
        gfn_fod.gf._invoke(path, exe, inp, dry=c.failed)
    text = (path/'calc.out').read_text()
    echo = re.findall(r'^\|\s*\d+> (.*)$', text.split('****END OF INPUT****')[0], re.M)
    if ('Program Version 7.0.0 ' not in text or (path/'calc.inp').read_text() != inp
            or '\n'.join(echo).rstrip() != inp.rstrip()):
        raise ValueError(f'inconsistent native calculation at {key}')
    row = dict(input=inp, temperature=c.temperature)
    if c.failed:
        if (FAILURE not in text or 'ORCA TERMINATED NORMALLY' in text
                or 'FINAL SINGLE POINT ENERGY' in text or 'N_FOD' in text):
            raise ValueError(f'expected ALPB startup failure at {key}')
        return key, dict(row, scf=FAILURE)
    special = c.model in ('gas', 'alpb')
    if ('ORCA TERMINATED NORMALLY' not in text or 'SCF CONVERGED AFTER' not in text
            or 'SCF NOT CONVERGED' in text or ('Using special xTB SCF mixer' in text) != special
            or ('Setting regular ORCA SCF and ShellPairData' in text) == special
            or ('ALPB gradient' in text) != (c.model == 'alpb')
            or not re.search(r'XTB-Hamiltonian +Method +\.+ +GFN'+str(c.gfn)+r'-xTB\b', text)):
        raise ValueError(f'unexpected native SCF at {key}')
    if not special:
        label = {'iefpcm': 'IEF-PCM', 'ssvpe': 'SS(V)PE', 'dpcm-original': 'DPCM (ORIGINAL)',
                 'nle': 'NONLOCAL', 'joint': 'SLIC + PV + GOSTSHYP'}.get(c.model, c.model.upper())
        if ('Components used: SVDW-DROP CAVITY, '+label not in text
                or 'v1.2.1-alpha (ba52c8c)' not in text):
            raise ValueError(f'unexpected MOIST model at {key}')
    if c.fod:
        if text.count('FOD BASED MULLIKEN REDUCED ORBITAL CHARGES') != 1:
            raise ValueError(f'missing FOD analysis at {key}')
        row.update(gfn_fod._parse_fod(path, text, c.method, c.name))
        row['reduced'] = _reduced(text, c.name)
    else:
        if 'N_FOD' in text or 'FOD BASED' in text:
            raise ValueError(f'unexpected FOD printout at {key}')
        row.update(gfn_fod.gf._parse(path, text, c.name))
    return key, row


def _validate(data):
    rows = data['rows']
    if data['meta'] != META or set(rows) != set(CASES):
        raise ValueError('inconsistent native GFN thermal archive')
    for key, c in CASES.items():
        row = rows[key]
        if row['input'] != c.deck() or row['temperature'] != c.temperature:
            raise ValueError(f'inconsistent native input at {key}')
        if c.failed:
            if set(row) != {'input', 'temperature', 'scf'} or row['scf'] != FAILURE:
                raise ValueError(f'inconsistent failed job at {key}')
            continue
        q, mult, geom = gfn_fod.gf.MOLECULES[c.name]
        nat = len(geom.split(';'))
        p, levels = np.array(row['populations']), np.array(row['orbitals'])
        grad = np.array(row['gradient'])
        n = NVAL[c.name]
        count = np.array([(n-q+mult-1)/2, (n-q-mult+1)/2] if c.spin else [n-q])
        if (p.shape != (nat, len(count)) or grad.shape != (nat, 3)
                or levels.ndim != 3 or levels.shape[0] != len(count) or levels.shape[2] != 2
                or not np.isfinite(np.r_[row['energy'], grad.ravel(), levels.ravel(), p.ravel()]).all()
                or np.max(abs(levels[:, :, 0].sum(1)-count)) > 6.e-4
                or c.spin and abs(p[:, 1].sum()-mult+1) > 3.e-6):
            raise ValueError(f'inconsistent orbitals or populations at {key}')
        if c.fod:
            table = np.array(row['reduced'])
            spin = row['fod_by_spin']
            reference = {'water': [6, 1, 1], 'oh': [6, 1], 'fecl2': [8, 7, 7]}[c.name]
            if (table.shape != (nat, len(LABELS)) or not np.isfinite(table).all()
                    or not np.isfinite([row['fod'], *spin]).all()
                    or len(spin) != 2*c.spin or spin and abs(sum(spin)-row['fod']) > 2.e-6
                    or abs(table.sum()-row['fod']) > 1.e-5
                    or np.max(abs(p[:, 0]+table.sum(1)-reference)) > 6.e-6):
                raise ValueError(f'inconsistent FOD tables at {key}')
        else:
            base = rows[key.removesuffix('/off')]
            if (abs(sum(p[:, 0])-q) > 3.e-6 or abs(row['energy']-base['energy']) > 1.e-10
                    or not np.allclose(grad, base['gradient'], rtol=0., atol=1.e-9)
                    or not np.array_equal(levels, base['orbitals'])):
                raise ValueError(f'XTBFOD affected the SCF at {key}')
    return data


def generate(folder, exe=None, workers=1):
    if exe is not None:
        folder.mkdir(parents=True, exist_ok=True)
        if next(folder.iterdir(), None) is not None:
            raise ValueError('use an empty folder for a fresh native GFN FOD run')
    with ThreadPoolExecutor(workers) as pool:
        data = dict(pool.map(lambda k: _record(folder, k, exe), CASES))
    return _validate(dict(meta=META, rows=data))


def read(path=DATA):
    return _validate(json.loads(path.read_text()))


def stencil(data, key, field):
    """Fourth-order differences at the native electronic temperature."""
    h = STEPS[key]
    r = data['rows']
    a, b, c, d = [np.asarray(r[key+f'/{i:+d}'][field]) for i in OFFSETS]
    center = np.asarray(r[key][field])
    return (a-8*b+8*c-d)/(12*h), (-a+16*b-30*center+16*c-d)/(12*h*h)


def compare(key, data, device='cpu'):
    from electrolites.gfn import GFN
    from electrolites.gfn_fod import ORBITALS
    c, row = CASES[key], data['rows'][key]
    if c.failed:
        raise ValueError(f'no converged native reference for {key}')
    mol = pcm.pv.molecule(gfn_fod.gf.MOLECULES[c.name])
    mf = GFN(mol, c.gfn, device=device, **c.settings()).run()
    occ, levels = np.moveaxis(np.asarray(row['orbitals']), -1, 0)
    out = dict(name=key, device=device, energy=mf.e_tot-row['energy'],
               gradient=abs(mf.gradient()-row['gradient']).max(),
               occupation=abs(np.atleast_2d(mf.mo_occ)-occ).max(),
               orbital=abs(np.atleast_2d(mf.mo_energy)-levels).max())
    p = np.array(row['populations'])
    if c.spin:
        out['spin'] = abs(mf.spins-p[:, 1]).max()
    if not c.fod:
        return dict(out, charge=abs(mf.charges-p[:, 0]).max())
    a = mf.fod_analysis()
    order = [ORBITALS.index(label) for label in LABELS]
    out.update(fod=a.n_fod-row['fod'], column=abs(a.charge_column-p[:, 0]).max(),
               reduced=abs(a.orbital_fod[:, order]-row['reduced']).max())
    if c.spin:
        out['fod_spin'] = abs(a.n_fod_spin-row['fod_by_spin']).max()
    if key in STEPS:
        r = mf.thermal_response()
        de, d2e = stencil(data, key, 'energy')
        out.update(d_energy=r.d_free_energy-de, d2_energy=r.d2_free_energy-d2e,
                   curvature=r.lowest_curvature, residual=r.residual, gap=r.minimum_gap)
        if r.d_fod is not None:
            out.update(d_fod=r.d_fod.n_fod-stencil(data, key, 'fod')[0],
                       d_reduced=abs(r.d_fod.orbital_fod[:, order]
                                     -stencil(data, key, 'reduced')[0]).max())
    return out


if __name__ == '__main__':
    pcm._cli(CASES, generate, read, compare, __doc__)
