"""Compare EDA preparation energies with isolated ORCA 7 fragment optimizations."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from scipy.spatial.distance import pdist

from benchmarks.eda_nocv import SYSTEMS, DATA

ARCHIVE = Path(__file__).with_name('data')/'eda_preparation_orca7.json'


BASIS = 'def2-SVP'
METHODS = {'hf': 'HF', 'pbe': 'PBE', 'pbe0': 'PBE0'}
GEOM = json.loads(DATA.read_text())['geometries_angstrom']
GEOM.update(anion='Cl 0 0 0; O 0 0 3.25; H .03 .10 2.20; H .2 .86 3.49',
            trimer='F .4 .1 0; H .6 0 1.02; F 0 0 2.79; H 0 .1 3.73; He 3 0 0',
            spin='O 0 0 0; H .04 .02 1.03; He .5 .1 3.4',
            hi='I 0 0 0; H .11 0 1.74; He .25 .04 4.5')
FRAGMENTS = dict(SYSTEMS, anion=([[0], [1, 2, 3]], [-1, 0], [0, 0]),
                 trimer=([[0, 1], [2, 3], [4]], [0, 0, 0], [0, 0, 0]),
                 spin=([[0, 1], [2]], [0, 0], [1, 0]),
                 hi=([[0, 1], [2]], [0, 0], [0, 0]))
CASES = {name+'-'+method: (name, method) for name in FRAGMENTS for method in METHODS}


def decks():
    for key, (name, method) in CASES.items():
        atoms = GEOM[name].split(';')
        for i, (frag, charge, spin) in enumerate(zip(*FRAGMENTS[name])):
            xyz = '\n'.join(atoms[j].strip() for j in frag)
            for task in (['EnGrad', 'VeryTightOpt'] if len(frag) > 1 else ['EnGrad']):
                yield f'{key}-{i}-{task}', (
                    f'! {METHODS[method]} {BASIS} {task} VeryTightSCF DefGrid3 NoRI '
                    'NoSym NoAutoStart\n%scf MaxIter 300 end\n'
                    f'* xyz {charge} {1+abs(spin)}\n{xyz}\n*\n')


def write(folder):
    for key, deck in decks():
        child = folder/key
        child.mkdir(parents=True)
        (child/'calc.inp').write_text(deck)


def final_decks(folder):
    """Always recompute the gradient at the final XYZ in a fresh process."""
    for key, deck in decks():
        if not key.endswith('-VeryTightOpt'):
            continue
        opt = folder/key
        text = (opt/'calc.out').read_text()
        if ('THE OPTIMIZATION HAS CONVERGED' not in text or
                'ORCA TERMINATED NORMALLY' not in text or
                (opt/'calc.inp').read_text() != deck or
                (opt/'status').read_text().strip() != '0'):
            raise ValueError(f'not a converged optimization {key}')
        xyz = (opt/'calc.xyz').read_text().splitlines()
        lines = deck.splitlines()
        if (len(xyz)-2 != int(xyz[0]) or
                [x.split()[0] for x in xyz[2:]] != [x.split()[0] for x in lines[3:-1]]):
            raise ValueError('unexpected final geometry')
        yield key.replace('-VeryTightOpt', '-final'), (
            '\n'.join(lines[:3]+xyz[2:]+['*', '']).replace('VeryTightOpt', 'EnGrad'))


def write_final(folder):
    for key, deck in final_decks(folder):
        child = folder/key
        child.mkdir()
        (child/'calc.inp').write_text(deck)


def orientation(name):
    if name != 'spin':
        return np.eye(3)
    # In OH...He put the bond along z and helium in the xz plane.
    # This fixes the two transverse pi directions for the grid SCF.
    o, h, he = np.array([x.split()[1:] for x in GEOM[name].split(';')], float)
    z = (h-o)/np.linalg.norm(h-o)
    y = np.cross(z, he-o)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


CONTROL = 'water_dimer-hf-0'
H = .0008
BOHR = .5291772083   # native coordinate conversion for the property file


def optimization(path):
    """Read the last indexed gradient and the separately indexed final geometry."""
    props = (path/'calc.property.txt').read_text()

    def indexed(label):
        blocks = props.split('$'+label+'\n')[1:]
        return {int(s.split('&GeometryIndex')[1].split()[0]): s.split('$End')[0]
                for s in blocks}

    geom, grad = indexed('Geometry'), indexed('SCF_Nuc_Gradient')
    last, final = max(grad), max(geom)
    if last != final-1:
        raise ValueError(f'unexpected property indices in {path}')

    def coords(i):
        block = geom[i].split('&CartesianCoordinates')[1].splitlines()
        if '&Units "Bohr"' not in block[0]:
            raise ValueError('unexpected geometry unit')
        return np.array([line.split()[1:] for line in block[1:] if line.strip()], float)

    x, y = coords(last), coords(final)
    vals = grad[last].split('&grad [')[1].splitlines()[1:]
    raw = [row.split() for row in vals if len(row.split()) == 2]
    if [int(i) for i, _ in raw] != list(range(x.size)):
        raise ValueError('incorrect gradient size')
    g = np.array([float(v) for _, v in raw]).reshape(x.shape)
    return last, x, y, g


def extra_decks(folder):
    for key, deck in final_decks(folder):
        base = key.removesuffix('-final')
        _, before, after, _ = optimization(folder/(base+'-VeryTightOpt'))
        lines = deck.splitlines()
        elements = [row.split()[0] for row in lines[3:-1]]

        def at(x):
            atoms = [symbol+' '+' '.join(f'{v:.14f}' for v in r*BOHR)
                     for symbol, r in zip(elements, x, strict=True)]
            return '\n'.join(lines[:3]+atoms+['*', ''])

        yield base+'-previous', at(before)
        if base == CONTROL:
            lines[0] = lines[0].replace('VeryTightSCF', 'ExtremeSCF')
            yield base+'-tight', at(after)
            yield base+'-old', at(before)
            for step in (-2, -1, 1, 2):
                trial = after.copy()
                trial[2, 0] += H*step
                yield base+f'-dx{step:+d}', at(trial)


def write_controls(folder):
    for key, deck in extra_decks(folder):
        out = folder/key
        out.mkdir()
        (out/'calc.inp').write_text(deck)


def mean_field(key, gpu=False, grid=4):
    name, method = CASES[key]
    frags, charges, spins = FRAGMENTS[name]
    mol = gto.M(atom=GEOM[name], basis=BASIS, charge=sum(charges), spin=sum(spins),
                ecp={'I': BASIS} if name == 'hi' else {}, verbose=0, parse_arg=False)
    if name == 'spin':
        xyz = mol.atom_coords() @ orientation(name)
        xyz[abs(xyz) < 1.e-12] = 0.
        mol.set_geom_(xyz, unit='Bohr')
    if method == 'hf':
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=method)
        mf.grids.level = grid
        if name == 'spin':
            # A pruned rule lifts the transverse OH degeneracy enough to
            # trap the hybrid SCF away from its gradient threshold.
            mf.grids.prune = None
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 5.e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('complex did not converge')
    return mf


def engrad(path, deck, expected=None):
    if (path/'calc.inp').read_text() != deck or (path/'status').read_text().strip() != '0':
        raise ValueError(f'unexpected input or exit {path}')
    text = (path/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'wrong version or termination {path}')
    rows = (path/'calc.engrad').read_text().splitlines()
    a = np.array(' '.join(x for x in rows if '#' not in x).split(), dtype=float)
    e = float(text.rsplit('FINAL SINGLE POINT ENERGY', 1)[1].split()[0])
    n = len(deck.splitlines())-4
    if (a.size != 2+7*n or a[0] != n or not np.isfinite(a).all()
            or abs(e-a[1]) > 2.e-9):
        raise ValueError(f'inconsistent energy or dimensions {path}')
    geom = a[2+3*n:].reshape(n, 4)
    xyz = np.array([x.split()[1:] for x in deck.splitlines()[3:-1]], float)/BOHR
    if expected is not None:
        xyz = expected
    charges = np.array([gto.charge(x.split()[0]) for x in deck.splitlines()[3:-1]])
    if not np.array_equal(geom[:, 0], charges) or abs(geom[:, 1:]-xyz).max() > 2.e-7:
        raise ValueError(f'wrong geometry {path}')
    return dict(energy=e, gradient=a[2:2+3*n].reshape(n, 3).tolist(),
                xyz=xyz.tolist(), printed_xyz=geom[:, 1:].tolist(), deck=deck)


def extract(folder):
    rows = {}
    for key, deck in list(decks())+list(final_decks(folder))+list(extra_decks(folder)):
        path = folder/key
        if key.endswith('-VeryTightOpt'):
            i, before, after, g = optimization(path)
            row = engrad(path, deck, after)
            row.update(gradient_index=i, geometry_index=i+1,
                       indexed=g.tolist(), before=before.tolist())
            rows[key] = row
        else:
            rows[key] = engrad(path, deck)
    return rows


def check(rows):
    """Check all 141 jobs including gradient provenance and the energy stencil."""
    requested = dict(decks())
    expected = set(requested)
    audit = []
    for key, deck in requested.items():
        if rows[key]['deck'] != deck:
            raise ValueError(f'changed deck {key}')
        if not key.endswith('-VeryTightOpt'):
            continue
        base = key.removesuffix('-VeryTightOpt')
        a, b = base+'-previous', base+'-final'
        expected.update([a, b])
        opt, prev, final = rows[key], rows[a], rows[b]
        indexed = np.asarray(opt['indexed'])
        printed = np.asarray(opt['gradient'])
        if (not np.isfinite(indexed).all() or not np.isfinite(opt['before']).all()
                or opt['geometry_index'] != opt['gradient_index']+1
                or abs(np.asarray(prev['xyz'])-opt['before']).max() > 1.e-8
                or abs(np.asarray(final['xyz'])-opt['xyz']).max() > 1.e-8
                or abs(np.asarray(final['printed_xyz'])-opt['printed_xyz']).max() > 2.e-7
                or abs(opt['energy']-final['energy']) > 2.e-8
                or abs(indexed-printed).max() > 1.01e-12):
            raise ValueError(f'inconsistent geometry history {key}')
        audit.append(dict(name=key, index=opt['gradient_index'],
                          indexed=abs(indexed-printed).max(),
                          previous=abs(prev['gradient']-printed).max(),
                          final=abs(final['gradient']-printed).max()))
    keys = [CONTROL+f'-dx{step:+d}' for step in (-2, -1, 1, 2)]
    expected.update(keys)
    expected.update([CONTROL+'-tight', CONTROL+'-old'])
    if set(rows) != expected:
        raise ValueError('unexpected controls')
    for key, r in rows.items():
        lines = r['deck'].splitlines()
        base = CONTROL if key in keys else key.rsplit('-', 1)[0]
        source = requested[base+'-EnGrad'].splitlines()
        if key in keys or key in (CONTROL+'-tight', CONTROL+'-old'):
            source[0] = source[0].replace('VeryTightSCF', 'ExtremeSCF')
        if (not key.endswith('-VeryTightOpt') and
                (lines[:3] != source[:3] or lines[-1] != source[-1]
                 or [x.split()[0] for x in lines[3:-1]] != [x.split()[0] for x in source[3:-1]])):
            raise ValueError(f'inconsistent command or atom order {key}')
        if not key.endswith('-VeryTightOpt'):
            xyz = np.array([x.split()[1:] for x in lines[3:-1]], float)/BOHR
            if abs(xyz-r['xyz']).max() > 1.e-10:
                raise ValueError(f'changed position {key}')
        if (np.shape(r['gradient']) != np.shape(r['xyz']) or
                not np.isfinite(np.array(r['xyz'])).all() or
                not np.isfinite(np.array(r['printed_xyz'])).all() or
                not np.isfinite(np.array(r['gradient'])).all() or
                not np.isfinite(r['energy']) or
                not abs(np.asarray(r['printed_xyz'])-r['xyz']).max() < 2.e-7):
            raise ValueError(f'invalid gradient or geometry {key}')
    for k, off in zip(keys, (-2, -1, 1, 2)):
        x = np.asarray(rows[CONTROL+'-final']['xyz']).copy()
        x[2, 0] += off*H
        if abs(x-rows[k]['xyz']).max() > 1.e-8:
            raise ValueError('wrong displacement')
    for key, source in (('tight', 'xyz'), ('old', 'before')):
        diff = np.asarray(rows[CONTROL+'-'+key]['xyz'])-rows[CONTROL+'-VeryTightOpt'][source]
        if abs(diff).max() > 1.e-8:
            raise ValueError('wrong control position')
    a, b, c, d = [rows[k]['energy'] for k in keys]
    return audit, (a-8*b+8*c-d)/(12*H)


def read(path=ARCHIVE):
    data = json.loads(path.read_text())
    if (data.get('program') != 'ORCA 7.0.0' or
            data.get('units') != dict(energy='Eh', xyz='bohr', gradient='Eh/bohr')):
        raise ValueError('unexpected reference program')
    check(data['rows'])
    return data['rows']


def guesses(key, mf):
    """Fix a reproducible initial orientation for the open-shell OH density."""
    if CASES[key][0] != 'spin':
        return None
    m = gto.M(atom=list(zip(['O', 'H'], mf.mol.atom_coords()[:2])),
              unit='Bohr', basis=BASIS, spin=1, symmetry='C2v',
              verbose=0, parse_arg=False)
    if CASES[key][1] == 'hf':
        seed = scf.UHF(m)
    else:
        seed = dft.UKS(m, xc=CASES[key][1])
        seed.grids.level = mf.grids.level
        seed.grids.prune = None
    seed.conv_tol, seed.conv_tol_grad = 1.e-12, 1.e-9
    seed.kernel()
    if not seed.converged:
        raise RuntimeError('OH symmetry guess failed')
    return [seed.make_rdm1(), None]


def compare(key, rows, *, gpu=False, cp=False, grid=4):
    from electrolites.eda_nocv import eda
    name = CASES[key][0]
    mf = mean_field(key, gpu, grid)
    res = eda(mf, *FRAGMENTS[name], counterpoise=cp, relaxed='optimize',
              fragment_dm0=guesses(key, mf), conv_tol=1.e-11)
    total = 0.
    for i, (frag, result) in enumerate(zip(res['fragments'], res['optimizations'])):
        start = rows[key+f'-{i}-EnGrad']
        end = rows.get(key+f'-{i}-final', start)
        native = start['energy']-end['energy']
        total += native
        diff = pdist(result['coords'])-pdist(end['xyz'])
        yield dict(name=key, index=i, prep=res['preparation_fragments'][i],
                   native=native, error=res['preparation_fragments'][i]-native,
                   start=frag['energy_own']-start['energy'],
                   end=result['energy']-end['energy'],
                   gradient0=abs(result['initial_gradient'] @ orientation(name).T
                                 - start['gradient']).max(),
                   gradient=abs(result['gradient']).max(),
                   native_gradient=np.max(np.abs(end['gradient'])),
                   distance=abs(diff).max(initial=0.), steps=result['steps'])
    yield dict(name=key, total=res['preparation'], error=res['preparation']-total,
               closure=res['total']-res['interaction']-res['preparation'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--write', type=Path)
    p.add_argument('--write-final', type=Path)
    p.add_argument('--folder', type=Path)
    p.add_argument('--write-controls', type=Path)
    p.add_argument('--archive', type=Path)
    p.add_argument('--audit', action='store_true')
    p.add_argument('--case', nargs='+', choices=list(CASES))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--cp', action='store_true')
    p.add_argument('--grid', type=int, default=4)
    args = p.parse_args()
    if args.write:
        return write(args.write)
    if args.write_final:
        return write_final(args.write_final)
    if args.write_controls:
        return write_controls(args.write_controls)
    rows = extract(args.folder) if args.folder else read()
    audit, slope = check(rows)
    if args.archive:
        if not args.folder:
            p.error('--archive requires --folder')
        args.archive.write_text(json.dumps(dict(program='ORCA 7.0.0', rows=rows,
            units=dict(energy='Eh', xyz='bohr', gradient='Eh/bohr')), sort_keys=True,
            allow_nan=False, separators=(',', ':'))+'\n')
        return
    if args.audit:
        for row in audit:
            print(json.dumps(row))
        print(json.dumps(dict(derivative=slope,
                              opt=rows[CONTROL+'-VeryTightOpt']['gradient'][2][0],
                              final=rows[CONTROL+'-final']['gradient'][2][0],
                              tight=rows[CONTROL+'-tight']['gradient'][2][0],
                              previous=rows[CONTROL+'-old']['gradient'][2][0])))
        return
    for case in args.case or CASES:
        for row in compare(case, rows, gpu=args.gpu, cp=args.cp, grid=args.grid):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
