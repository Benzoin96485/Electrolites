"""Reproduce ORCA 7 CHELPG lattices, molecular potentials and charges."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from benchmarks.efg_hfc_grad import TightDIIS
from electrolites import chelpg
from electrolites._esp_grid import BOHR

DATA = Path(__file__).with_name('data')/'chelpg_orca7.json'
WATER = 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
SYSTEMS = {
    'water': (WATER, 0, 0),
    'rotated': ('O .123 -.4 .1; H -.32 .42 .64; H .64 -.07 -.59', 0, 0),
    'peroxide': ('O 0 0 0; O 0 0 1.45; H 0 .96 -.13; H .91 -.18 1.69', 0, 0),
    'co': ('C 0 0 0; O .34 .07 1.1', 0, 0),
    'hcn': ('H 0 0 -1.058; C 0 0 0; N 0 0 1.16', 0, 0),
    'h2co': ('C 0 0 0; O 1.21 0 0; H -.57 .926 0; H -.57 -.926 0', 0, 0),
    'methane': ('C 0 0 0; H .63 .63 .63; H .63 -.63 -.63; H -.63 .63 -.63; H -.63 -.63 .63', 0, 0),
    'ammonium': ('N .1 .2 .3; H .7 .8 .9; H .7 -.4 -.3; H -.5 .8 -.3; H -.5 -.4 .9', 1, 0),
    'hydronium': ('O .2 -.1 .4; H 1.13 -.1 .04; H -.27 .72 .04; H -.27 -.92 .04', 1, 0),
    'oh': ('O -.12 .08 .01; H 0 0 .98', 0, 1),
    'nh2': ('N 0 0 0; H .81 0 .59; H -.81 0 .59', 0, 1),
    'fluoride': ('F .31 -.13 .21', -1, 0),
    'acetate': ('C 0 0 0; C 1.51 0 0; O 2.15 1.09 0; O 2.15 -1.09 0; '
                'H -.36 .992 0; H -.36 -.496 .859; H -.36 -.496 -.859', -1, 0),
    'lif': ('Li 0 0 0; F .1 .17 1.543', 0, 0),
    'nacl': ('Na .32 -.1 .6; Cl 1.211 .7 2.61', 0, 0),
    'hi': ('I .13 .9 .31; H .012 -.3 1.36', 0, 0),
    'kr': ('Kr .03 .04 .05', 0, 0),
}
ECP = {'I': 'def2-svp'}


def cases():
    for name in SYSTEMS:
        yield name, name, {}
        yield name+'-dip', name, {'dipole': True}
    for name in ('water', 'rotated', 'nh2', 'peroxide', 'methane', 'hcn', 'h2co', 'nacl', 'lif'):
        yield name+'-bw', name, {'radii': 'bw'}
    for name in ('water', 'rotated', 'ammonium'):
        yield name+'-large', name, {'spacing': .1}
    yield 'water-fine', 'water', {'spacing': .2}
    yield 'water-wide', 'water', {'rmax': 3.6}
    yield 'acetate-alt', 'acetate', {'spacing': .235, 'rmax': 3.42, 'radii': 'bw'}


def recipe(system, options, *, method='CHELPG', extra=''):
    geom, charge, spin = SYSTEMS[system]
    key = 'UHF' if spin else 'RHF'
    if options.get('spacing') == .1 and method == 'CHELPG':
        method += '(LARGE)'
    ctrl = dict(grid=options.get('spacing'), rmax=options.get('rmax'),
                vdwradii=options.get('radii'), dipole=options.get('dipole'))
    params = ' '.join(f'{k} {v}' for k, v in ctrl.items()
                      if v is not None and not (k == 'grid' and method.endswith('(LARGE)')))
    return '\n'.join([f'! {key} def2-SVP ExtremeSCF NoRI NoCOSX NoSym NoAutoStart {method}',
                      f'%chelpg {params} {extra} end', f'*xyz {charge} {spin+1}',
                      *geom.split('; '), '*', ''])


def seed_oh(path, mol):
    """Recover the direction of the degenerate OH pi occupation before fitting."""
    from pyscf.tools import molden

    source, _, coeff, occ, *_ = molden.load(str(path/'calc.molden.input'), verbose=0)
    c, f = np.asarray(coeff), np.asarray(occ)
    if (mol.elements != source.elements or
            abs(mol.atom_coords()-source.atom_coords()).max() > 1.e-6 or
            c.shape != (2, mol.nao, mol.nao) or not np.isfinite(c).all() or
            f.shape != (2, mol.nao) or not np.isin(f, (0., 1.)).all() or
            not np.array_equal(f.sum(1), mol.nelec) or
            abs(c.transpose(0, 2, 1) @ mol.intor('int1e_ovlp') @ c-np.eye(mol.nao)).max() > 1.e-6):
        raise ValueError('incompatible OH orbitals')
    return (c*f[:, None, :]) @ c.transpose(0, 2, 1)


def reference(system, gpu=False, *, dm0=None):
    geom, charge, spin = SYSTEMS[system]
    atom = []
    for row in geom.split('; '):
        sym, *values = row.split()
        atom.append((sym, np.array(values, float)*(1./BOHR)))
    m = gto.M(atom=atom, unit='Bohr', basis='def2-svp', charge=charge, spin=spin,
              ecp={k: v for k, v in ECP.items() if k in dict(atom)}, verbose=0)
    mf = scf.UHF(m) if spin else scf.RHF(m)
    mf.direct_scf = False
    mf.DIIS = TightDIIS
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError(f'{system} failed SCF')
    del mf.DIIS
    return mf.to_gpu() if gpu else mf


def write(root):
    for tag, system, options in cases():
        path = root/tag
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(recipe(system, options))


def native(path, expected, key='CHELPG'):
    out = (path/'calc.out').read_text()
    if ((path/'calc.inp').read_text() != expected or int((path/'status').read_text())
            or 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out
            or 'SCF CONVERGED AFTER' not in out):
        raise ValueError(f'incomplete native calculation {path}')
    file = path/'calc.vpot'
    with file.open() as f:
        header = f.readline()
    n, count = int(header[:5]), int(header[5:])
    field = np.loadtxt(file, skiprows=n+1, ndmin=2)
    if field.shape != (count, 4) or not np.isfinite(field).all():
        raise ValueError(f'malformed potential {file}')
    prop = (path/'calc.property.txt').read_text()
    block = prop.split(f'$SCF_{key}_Population_Analysis\n')
    if len(block) != 2:
        raise ValueError(f'expected one {key} population table')
    lines = block[-1].split('$End')[0].split('&AtomicCharges ')[-1].splitlines()[3:3+n]
    if len(lines) != n or [int(s.split()[0]) for s in lines] != list(range(n)):
        raise ValueError(f'wrong site ordering in {path}')
    q = np.array([float(s.split()[1]) for s in lines])
    return field, q


def neutral_constraints(path, q):
    """Test the native output against its own neutral SCF moment."""
    props = (path/'calc.property.txt').read_text()
    last = props.split('&dipoleTotal ')[-1].splitlines()[3:6]
    target = np.array([float(s.split()[1]) for s in last])
    positions = props.split('&CartesianCoordinates ')[1].splitlines()[1:len(q)+1]
    coords = np.array([s.split()[1:] for s in positions], float)
    if target.shape != (3,) or coords.shape != (len(q), 3):
        raise ValueError('missing native geometry or dipole')
    return dict(scf_dipole=target.tolist(), q_sum=float(q.sum()),
                dipole_error=(q @ coords-target).tolist())


def sample(field, charges):
    idx = np.unique(np.linspace(0, len(field)-1, 17, dtype=int))
    return dict(count=len(field), charges=charges.tolist(), index=idx.tolist(),
                field=field[idx].tolist())


def compare(values, record, field=None):
    assert record['count'] == values['npoints'], (record['count'], values['npoints'])
    idx = record['index'] if field is None else slice(None)
    if field is None:
        field = np.asarray(record['field'])
    return dict(points=record['count'],
                grid=float(abs(values['grid'][idx]-field[:, 1:]).max()),
                esp=float(abs(values['potential'][idx]-field[:, 0]).max()),
                charges=float(abs(values['charges']-record['charges']).max()),
                dipole=float(abs(values['dipole']-values['target_dipole']).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', nargs='+', choices=[name for name, *_ in cases()])
    parser.add_argument('--oh-control', action='store_true',
                        help='also report independent OH occupations with a different orientation')
    args = parser.parse_args()
    if args.write:
        write(args.write)
        return
    data = {} if args.read else json.loads(DATA.read_text())
    mf = {}
    for tag, system, opt in cases():
        if args.case and tag not in args.case:
            continue
        field = None
        if args.read:
            field, q = native(args.read/tag, recipe(system, opt))
            data[tag] = sample(field, q)
            if opt.get('dipole') and not SYSTEMS[system][1]:
                data[tag].update(neutral_constraints(args.read/tag, q))
        if system == 'oh':
            free = reference(system)
            if args.read:
                seed = seed_oh(args.read/tag, free.mol)
                data[tag]['dm0'] = seed.tolist()
            matched = reference(system, args.gpu, dm0=np.asarray(data[tag]['dm0']))
            if args.oh_control:
                other = chelpg.kernel(free, **opt, return_grid=True)
                print(json.dumps(dict(tag=tag, unaligned=True, delta=free.e_tot-matched.e_tot,
                                      **compare(other, data[tag], field))), flush=True)
            state = matched
        else:
            if system not in mf:
                mf[system] = reference(system, args.gpu)
            state = mf[system]
        values = chelpg.kernel(state, **opt, return_grid=True)
        metrics = compare(values, data[tag], field)
        if 'dipole_error' in data[tag]:
            metrics['native_sum'] = data[tag]['q_sum']
            metrics['native_dipole_error'] = float(np.max(np.abs(data[tag]['dipole_error'])))
        print(json.dumps(dict(tag=tag, gpu=args.gpu, **metrics), allow_nan=False), flush=True)
    if args.save:
        if args.case or not args.read:
            parser.error('regenerate the complete archive with --read')
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
