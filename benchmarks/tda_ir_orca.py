"""ORCA 7 CIS Cartesian dipole derivatives and LiH vibrational strengths."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .tda_hessian_orca import DATA as HESSIAN

DATA = Path(__file__).with_name('data')/'tda_ir_orca7.json'
MINIMA = {1: 3.5565324453466354, 4: 3.6205580917701528}
BOHR = .5291772083
INCREMENTS = (.002, .001)


def inputs():
    """Field-free controls. All geometry increments are in bohr."""
    for molecule, roots in [('lih', ('s1', 's4')), ('water', ('s1', 's2', 't1'))]:
        base = HESSIAN['cases'][molecule+'-hf-s1']['probe']['input']
        for root in roots:
            state = int(root[1])
            label = f'{molecule}-{root}'
            deck = base.replace(' IRoot 1\n', f' IRoot {state}\n')
            if molecule == 'lih':
                deck = deck.replace(' NRoots 4\n', ' NRoots 6\n')
                r = MINIMA[state]
                deck = deck.replace('H 0 0 1.60\n', f'H 0 0 {r*BOHR:.14f}\n')
            if root[0] == 't':
                deck = deck.replace('Triplets false', 'Triplets true')
                deck = deck.replace('IRootMult Singlet', 'IRootMult Triplet')
            else:
                yield label+'-freq', deck
                if molecule == 'lih' or root == 's1':
                    yield label+'-ground', deck.split('%tddft')[0]+'* xyz'+deck.split('* xyz')[1]
            for i, h in enumerate(INCREMENTS):
                num = deck.replace(' Freq ', ' NumFreq ')
                yield label+f'-num{i}', num.replace('%method', f'%freq\n Increment {h}\nend\n%method')
            if molecule == 'lih':
                for k in (0, -4, 4, -2, 2, -1, 1):
                    step = k*.001
                    probe = deck.replace(' Freq ', ' EnGrad ')
                    yield label+f'-g{k}', probe.replace(f'{r*BOHR:.14f}', f'{(r+step)*BOHR:.14f}')


def controls():
    """Test density retention and population flags, and two independent mixed differences."""
    base = dict(inputs())
    for state in MINIMA:
        name = f'lih-s{state}'
        for tag in ('freq', 'num1'):
            deck = base[f'{name}-{tag}']
            yield f'{name}-keep-{tag}', deck.replace('! HF', '! KeepDens HF')
            yield f'{name}-upop-{tag}', deck.replace('%tddft\n', '%tddft\n UPop true\n')
        for h in (4, 2, 1):
            for sign in (1, -1):
                k = sign*h
                for displacement in (0, h, -h):
                    deck = base[f'{name}-g{displacement}']
                    field = f' EField 0,0,{k*.0001:.7f}\n EFieldOrigin 0,0,0\n'
                    yield f'{name}-f{k}-g{displacement}', deck.replace('%scf\n', '%scf\n'+field)


def _job(folder, deck, root):
    text = (folder/'calc.out').read_text()
    if ((folder/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text
            or text.count('ORCA TERMINATED NORMALLY') != 1):
        raise ValueError(f'{folder}: expected this ORCA 7.0.0 input and normal termination')
    ground = float(re.search(r'^Total Energy\s*:\s*([-\d.]+) Eh', text, re.M)[1])
    energy = float(re.search(r'^FINAL SINGLE POINT ENERGY\s+([-\d.]+)', text, re.M)[1])
    if root is None:
        if 'IROOT ' in text or abs(ground-energy) > 1.e-10:
            raise ValueError(f'{folder}: expected an SCF control')
    else:
        triplet = root[0] == 't'
        index = int(root[1])
        label = ('TRIPLET ' if triplet else '')+f'IROOT {index}'
        pattern = 'Triplet root' if triplet else 'Root'
        de = re.search(r'DE\(CIS\)\s*=\s*([\d.]+) Eh \('+pattern+r'\s+(\d+)\)', text)
        if (not re.search(r'^\s*'+label+r'\s*$', text, re.M) or not de or int(de[2]) != index
                or abs(energy-ground-float(de[1])) > 6.e-10):
            raise ValueError(f'{folder}: unexpected state')
    return text, energy, ground


def _probe(folder, deck, text, energy, ground, mol, root):
    from .cas_xray import orbitals
    from .tda_response_orca import _moments
    from .triplet_cpcm_orca import _properties

    engrad = (folder/'calc.engrad').read_text()
    values = [float(v) for v in engrad.splitlines() if not v.startswith('#') and len(v.split()) == 1]
    xyz = np.array([line.split()[1:] for line in engrad.strip().splitlines()[-2:]], float)
    if (len(values) != 8 or values[0] != 2 or abs(energy-values[1]) > 1.e-11
            or np.max(abs(mol.atom_coords()-xyz)) > 5.1e-8):
        raise ValueError(f'{folder}: energy or geometry mismatch')
    index = int(root[1])
    e, sector = _properties(folder, 1, index, 'CIS', ground, values)
    prop = (folder/'calc.property.txt').read_text().split('$SCF_Dipole_Moment\n')[1].split('$End')[0]
    mu0 = float(prop.split('&dipoleTotal [')[1].splitlines()[5].split()[1])
    mu = _moments(folder, deck)[2]
    data = json.loads((folder/'calc.json').read_text())
    td, = data['Molecule']['TD-DFT']
    x = np.array(td['X'][1:])
    if (td['IRoot'] != index or td['Multiplicity'] != 1 or td['TDA'] != 'ON'
            or td['OrbWin'] != [0, 1, 2, 13] or abs(td['Energy']-e+ground) > 1.e-10
            or abs(np.linalg.norm(x)-1) > 1.e-10 or len(sector) != 6):
        raise ValueError(f'{folder}: state export mismatch')
    gap = float(np.min(abs(np.delete(sector, index-1)-sector[index-1])))
    return (mol, orbitals(mol, data), x/np.sqrt(2)), dict(
        energy=e, ground=ground, gap=gap, slope=values[-1], dipole=mu, scf_dipole=mu0)


def _modes(folder, deck, text, energy, mol, root):
    from .vpt2_zpe import _read_hessian

    path = folder/'calc.hess'
    xyz, h = _read_hessian(path)
    content = path.read_text()

    def lines(key):
        section = content.split('$'+key+'\n')[1].split('$')[0]
        return [s for s in section.splitlines() if s.strip() and not s.startswith('#')]

    numeric = ' NumFreq ' in deck
    expected = 'YES' if root is None and not numeric else 'NO'
    if (('EXCITED STATE HESSIAN' in text) != bool(root and not numeric)
            or ('ORCA NUMERICAL FREQUENCIES' in text) != numeric
            or not re.search(r'^SCF Hessian\s+\.\.\.\s+'+expected+r'\s*$', text, re.M)):
        raise ValueError(f'{folder}: unexpected Hessian source')
    if numeric:
        step = float(re.search(r'Numerical increment\s+\.\.\.\s+(\S+) bohr', text)[1])
        if step != float(deck.split(' Increment ')[1].splitlines()[0]):
            raise ValueError(f'{folder}: unexpected numerical increment')
    atoms = [line.split() for line in lines('atoms')[1:]]
    apt = np.array([line.split() for line in lines('dipole_derivatives')[1:]], float)
    mass = [float(a[1]) for a in atoms]
    # Ground-state Freq stores coordinates shifted to the mass center.
    # Require the original axes and distances, allowing translation only.
    offset = xyz-mol.atom_coords()
    if ([a[0] for a in atoms] != [mol.atom_symbol(i) for i in range(mol.natm)]
            or np.max(abs(offset-offset[0])) > 1.e-8 or apt.shape != (xyz.size, 3)
            or not np.all(np.isfinite(apt))
            or (root and abs(float(lines('act_energy')[0])-energy) > 5.1e-7)):
        raise ValueError(f'{folder}: Hessian or dipole block mismatch')
    result = dict(energy=energy, mass=mass, derivatives=apt.tolist())
    if mol.natm == 2:
        # For the on-axis diatomic there is only one stretch.
        table = text.split('IR SPECTRUM\n')[-1]
        row = re.search(r'^\s*5:\s+(\S+)\s+\S+\s+(\S+)', table, re.M)
        if not row:
            raise ValueError(f'{folder}: expected an IR intensity')
        result.update(curvature=float(h[5, 5]), frequency=float(row[1]), intensity=float(row[2]))
        if '$ir_spectrum' in content:
            f, _, ir, *_ = map(float, lines('ir_spectrum')[-1].split())
            if abs(f-result['frequency']) > .0051 or abs(ir-result['intensity']) > .0051:
                raise ValueError(f'{folder}: IR table mismatch')
    return result


def all_inputs():
    yield from inputs()
    yield from controls()


def audit(path):
    from pyscf import gto
    from electrolites._ic_subspace import _singles
    from .cas_xray import molecule

    rows, vectors = {}, {}
    for tag, deck in all_inputs():
        folder = Path(path)/tag
        root = tag.split('-')[1] if '%tddft' in deck else None
        text, e, ground = _job(folder, deck, root)
        mol = molecule(deck, 'def2-svp')
        if ' EnGrad ' in deck:
            vectors[tag], rows[tag] = _probe(folder, deck, text, e, ground, mol, root)
        else:
            rows[tag] = _modes(folder, deck, text, e, mol, root)
    for tag, (mol, c, x) in vectors.items():
        center, b, y = vectors[tag.split('-')[0]+'-'+tag.split('-')[1]+'-g0']
        s = b.T @ gto.intor_cross('int1e_ovlp', center, mol) @ c
        overlap = abs(np.sum(y*_singles(s, 2, True)(x)))
        if overlap < .99:
            raise ValueError(f'{tag}: state change, overlap {overlap}')
        rows[tag]['overlap'] = float(overlap)
    return rows


def archive():
    return json.loads(DATA.read_text())


def mixed(rows, state):
    """Dipole derivative d(mu_z)/dR_H from three independent ORCA observables."""
    name = f'lih-s{state}'
    values = []
    for h in (4, 2, 1):
        dr, df = .001*h, .0001*h

        def delta(key):
            return (rows[f'{name}-g{h}'][key]-rows[f'{name}-g{-h}'][key])/(2*dr)

        def gradient(k):
            return rows[f'{name}-f{k}-g0']['slope']

        def difference(k):
            return rows[f'{name}-f{k}-g{h}']['energy']-rows[f'{name}-f{k}-g{-h}']['energy']

        values.append(dict(dipole=delta('dipole'), scf=delta('scf_dipole'),
                           gradient=-(gradient(h)-gradient(-h))/(2*df),
                           energy=-(difference(h)-difference(-h))/(4*dr*df)))
    values.append({k: (4*values[1][k]-v)/3 for k, v in values[0].items()})
    values.append({k: (4*values[2][k]-v)/3 for k, v in values[1].items()})
    return values


def report(rows):
    for state in MINIMA:
        name = f'lih-s{state}'
        jobs = [r for tag, r in rows.items() if tag.startswith(name) and 'overlap' in r]
        controls = {k: rows[f'{name}-{k}'] for k in ('ground', 'freq', 'num0', 'num1')}
        yield dict(case=name, gap=min(r['gap'] for r in jobs), overlap=min(r['overlap'] for r in jobs),
                   derivatives={k: v['derivatives'][5][2] for k, v in controls.items()},
                   intensity={k: v['intensity'] for k, v in controls.items()}, mixed=mixed(rows, state))
    from .tda_response_orca import archive as fields, estimates
    data = fields()
    scf = np.array(rows['water-s1-ground']['derivatives'])
    for root in ('s1', 's2', 't1'):
        name = 'water-'+root
        keys = ['num0', 'num1']
        if root != 't1':
            keys.append('freq')
        ref = estimates(data, 'hf-'+root)[-1]['dipole_derivative']
        yield dict(case=name, compared_to_ground={k: float(np.max(abs(scf-rows[name+'-'+k]['derivatives'])))
                                                  for k in keys},
                   mixed=float(np.max(abs(scf-ref))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument('--audit', type=Path)
    opt.add_argument('--collect', type=Path)
    opt.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for name, deck in all_inputs():
            folder = args.inputs/name
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'calc.inp').write_text(deck)
    else:
        data = audit(args.audit or args.collect) if args.audit or args.collect else archive()
        if args.collect:
            DATA.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        if args.audit:
            saved = archive()
            if data.keys() != saved.keys():
                raise ValueError('archive jobs changed')
            for key, row in data.items():
                if row.keys() != saved[key].keys():
                    raise ValueError(f'archive fields changed for {key}')
                for field, value in row.items():
                    np.testing.assert_allclose(value, saved[key][field], atol=1.e-11, rtol=0.)
        for record in report(data):
            print(json.dumps(record))
