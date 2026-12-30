"""Controlled ROHF comparisons for the two native MP2 backends.

Write case.inp and case.json.conf with --write DIR. In each directory
run orca case.inp >case.out 2>&1, then orca_2json case.gbw -json for
successful optimizations. Use --read DIR --save FILE to archive. The
default compares the archived jobs with independent SCF and OO solves.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm, polar

from electrolites.oomp2 import OOMP2, MP2
from .oomp2_regularization import CONFIG, matrices
from .oomp2_rohf_response import AUX, BOHR, OPTIONS, molecule, reference, slope, solve
from .regmp2_rohf import SYSTEMS

PATH = Path(__file__).with_name('data')/'oomp2_rohf.json'
SPINS = ('nh2', 'o2', 'h3')
STEP = .002
MODES = {
    'old': 'ROHF OO-RI-MP2 NoRI',
    'new': 'ROHF RIJK-OO-MP2 def2/JK',
    'fix': 'ROHF RI-MP2 NoRI',
    'rjk': 'ROHF RIJK-MP2 def2/JK',
    'leg': 'ROHF RI-MP2 RIJK def2/JK',
    'legu': 'UHF RI-MP2 RIJK def2/JK',
    'legr': 'RHF RI-MP2 RIJK def2/JK',
    'rk2': 'RHF RIJK-MP2 def2/JK',
    'uk': 'UHF RIJK-MP2 def2/JK',
    'core': 'ROHF RIJK-OO-MP2 def2/JK',
    'uhf': 'UHF RIJK-OO-MP2 def2/JK',
    'grad': 'ROHF RIJK-OO-MP2 def2/JK EnGrad',
}
CONDITIONS = {
    'bare': '',
    'kappa': 'DoRegMP2 true RegMP2Type 0 RegMP2Kappa 1.45',
    'small': 'DoRegMP2 true RegMP2Type 0 RegMP2Kappa 0.0001',
    'large': 'DoRegMP2 true RegMP2Type 0 RegMP2Kappa 100',
    'sigma': 'DoRegMP2 true RegMP2Type 1 RegMP2Sigma 0.9',
    'sigma2': 'DoRegMP2 true RegMP2Type 2 RegMP2Sigma 0.9',
    'scs': 'DoSCS true PS 1.2 PT 0.333333333333',
}


def cases():
    for name in (*SPINS, 'h2o'):
        atom, spin = SYSTEMS[name]
        for mode, keyword in MODES.items():
            if mode in ('legr', 'rk2') and spin:
                continue
            if mode in ('rjk', 'uk') and not spin:
                continue
            if mode in ('leg', 'legu') and name != 'nh2':
                continue
            if mode == 'core' and name in ('h2o', 'h3'):
                continue
            if mode == 'uhf' and not spin:
                keyword = keyword.replace('UHF', 'RHF')
            options = CONDITIONS
            if mode == 'old' or (not spin and mode not in ('uhf', 'rk2', 'legr')):
                options = ('bare', 'kappa')
            if mode == 'grad':
                options = ('bare', 'small') if spin else ('bare',)
            if mode == 'core':
                options = ('bare', 'small', 'scs')
            for kind in options:
                line = f'%mp2 {CONDITIONS[kind]} end\n' if CONDITIONS[kind] else ''
                core = 'FrozenCore' if mode == 'core' else 'NoFrozenCore'
                inp = (f'! {keyword} {core} ExtremeSCF NoAutoStart NoSym def2-SVP def2-SVP/C\n'
                       +line+f'* xyz 0 {1+spin}\n'+atom.replace('; ', '\n')+'\n*\n')
                yield f'{mode}-{name}-{kind}', name, mode, kind, inp
    yield from displacements()


def geometry_inputs():
    for name in ('nh2', 'o2', 'h3'):
        atom, spin = SYSTEMS[name]
        first, *rest = atom.split('; ')
        for tag, core in [('ae', 'NoFrozenCore'), ('fc', 'FrozenCore')]:
            if name == 'h3' and tag == 'fc':
                continue
            for i in (-4, -2, -1, 1, 2, 4, 0):
                if not i and tag == 'ae':
                    continue
                head = first.split()
                head[-1] = f'{float(head[-1])+i*BOHR*STEP:.13f}'
                geo = '\n'.join([' '.join(head), *rest])
                job = 'EnGrad ' if not i else ''
                inp = (f'! {job}ROHF RIJK-OO-MP2 def2/JK {core} ExtremeSCF NoAutoStart NoSym '
                       f'def2-SVP def2-SVP/C\n* xyz 0 {1+spin}\n{geo}\n*\n')
                yield f'fd{tag}-{name}-{i}', name, 'fd'+tag, str(i), inp


def displacements():
    yield from geometry_inputs()
    for key, name, group, kind, inp in geometry_inputs():
        yield key.replace('fd', 'fixd'), name, group.replace('fd', 'fixd'), kind, inp.replace(
            'RIJK-OO-MP2', 'RIJK-MP2')
    for name in ('nh2', 'o2', 'h3'):
        atom, spin = SYSTEMS[name]
        inp = ('! EnGrad ROHF RIJK-MP2 def2/JK NoFrozenCore ExtremeSCF NoAutoStart NoSym '
               'def2-SVP def2-SVP/C\n' + f'* xyz 0 {1+spin}\n'+atom.replace('; ', '\n')+'\n*\n')
        yield f'fixdae-{name}-0', name, 'fixdae', '0', inp


def write(path):
    for key, _, _, _, inp in cases():
        folder = path/key
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'case.inp').write_text(inp)
        (folder/'case.json.conf').write_text(json.dumps(CONFIG))


def array(a):
    return a.round(14).tolist()


def orbitals(path):
    data = json.loads((path/'case.json').read_text())['Molecule']
    d = data['Densities']
    d['pmp2re'], d['rmp2re'] = d['oomp2p'], d['oomp2r']
    s, (c,), p, r = matrices(data)
    occ = [m['Occupancy'] for m in data['MolecularOrbitals']['MOs']]
    na, nd = np.count_nonzero(occ), occ.count(2.)
    if occ != [2.]*nd+[1.]*(na-nd)+[0.]*(len(occ)-na):
        raise ValueError(f'unexpected occupations in {path}')
    d['pmp2re'], d['rmp2re'] = d['scfpoo'], d['scfroo']
    _, _, ref, spin = matrices(data)
    a, b = c[:, :na] @ c[:, :na].T, c[:, :nd] @ c[:, :nd].T
    np.testing.assert_allclose([ref, spin], [a+b, a-b], atol=2.e-9, rtol=0)
    np.testing.assert_allclose(c.T @ s @ c, np.eye(len(s)), atol=2.e-9, rtol=0)
    return s, c, p, r, (na, nd)


def rotations(path, name, tag, c, s, counts):
    """Align like occupations by block polar factors before differencing C."""
    na, nd = counts
    aligned = {}
    for i in (-4, -2, -1, 1, 2, 4):
        _, v, _, _, n = orbitals(path/f'fd{tag}-{name}-{i}')
        if n != counts:
            raise ValueError('occupation change in displacement')
        for a, b in [(0, nd), (nd, na), (na, len(c))]:
            w = v[:, a:b]
            w[:] = w @ polar(w.T @ s @ c[:, a:b])[0]
        aligned[i] = v
    out = []
    for t in (1, 2):
        dc = slope([aligned[t*i] for i in (-2, -1, 1, 2)], t*STEP)
        z = c.T @ s @ dc
        out.append(array(.5*(z-z.T)))
    return out


def collect(path):
    records = {}
    errors = ['ROHF wave function are not implemented',
              'Regularized MP2 density is not available yet',
              'error termination in GUESS']
    for key, name, mode, kind, inp in cases():
        folder = path/key
        if (folder/'case.inp').read_text() != inp:
            raise ValueError(f'wrong input {key}')
        text = (folder/'case.out').read_text()
        if not re.search(r'Program Version +7\.0\.0', text):
            raise ValueError(f'unexpected version {key}')
        rec = dict(input_sha256=sha256(inp.encode()).hexdigest(),
                   output_sha256=sha256(text.encode()).hexdigest())
        records[key] = rec
        if 'ORCA TERMINATED NORMALLY' not in text:
            reason = next((s for s in errors if s in text), None)
            if not reason:
                raise ValueError(f'unexpected termination {key}')
            rec['failure'] = reason
            continue
        rec['energy'] = float(text.split('FINAL SINGLE POINT ENERGY')[1].split()[0])
        rec['rio'] = 'RIJKMP2 CALCULATION SUMMARY' in text
        if mode in ('new', 'rjk', 'core', 'grad', 'fdae', 'fdfc', 'fixdae', 'fixdfc'):
            if 'ROHF (high-spin, doubles-only)' not in text:
                raise ValueError(f'wrong variant {key}')
        if ' EnGrad ' in inp:
            vals = [line for line in (folder/'case.engrad').read_text().splitlines()
                    if line.strip() and not line.startswith('#')]
            if abs(float(vals[1])-rec['energy']) > 1.e-10:
                raise ValueError(f'gradient energy mismatch {key}')
            g = np.array(vals[2:2+int(vals[0])*3], float).reshape(-1, 3)
            rec['gradient'] = array(g)
        if mode in ('new', 'core') and kind in ('bare', 'scs'):
            s, c, p, r, counts = orbitals(folder)
            rec.update(c=array(c), total=array(p), spin=array(r))
            its = re.findall(r'^\s*\d+\s+-[\d.]+\s+[-+.0-9eE]+\s+([0-9.eE+-]+)\s+'
                             r'(?:DAMP|MODI|BFGS|DIIS|BDII|AH)', text, re.M)
            rec['maxgrad'] = float(its[-1])
            if kind == 'bare':
                tag = 'ae' if mode == 'new' else 'fc'
                rec['rotation'] = rotations(path, name, tag, c, s, counts)
    return dict(version='7.0.0', step_bohr=STEP, cases=records)


def serialize(archive):
    """Keep each matrix row compact, with one field per line."""
    source = json.dumps(archive, indent=1, allow_nan=False)
    return re.sub(r'\[\s*[-+\d.eE]+(?:,\s*[-+\d.eE]+)*\s*\]',
                  lambda m: json.dumps(json.loads(m.group())), source)+'\n'


def energies(data, name, tag, fixed):
    prefix = ('fixd' if fixed else 'fd')+tag
    c = f'{prefix}-{name}-0'
    if tag == 'ae' and not fixed:
        c = f'grad-{name}-bare'
    out = []
    for t in (1, 2):
        es = [data[f'{prefix}-{name}-{i*t}']['energy'] for i in (-2, -1, 1, 2)]
        out.append(slope(es, STEP*t))
    return np.array(data[c]['gradient']), np.array(out)


def audit(data):
    """Check the inputs and compare the same switches on both backends."""
    expected = {key: sha256(inp.encode()).hexdigest() for key, _, _, _, inp in cases()}
    if {key: v['input_sha256'] for key, v in data.items()} != expected:
        raise ValueError('archive does not match these inputs')
    for key, name, mode, kind, _ in cases():
        row = data[key]
        if mode == 'old' or (name == 'h2o' and mode in ('fix', 'new', 'grad')):
            assert row['failure'].endswith(('implemented', 'GUESS'))
        elif mode == 'grad' and kind == 'small':
            assert 'density is not available' in row['failure']
        else:
            assert np.isfinite(row['energy'])
            assert row['rio'] == (mode not in ('fix', 'leg', 'legu', 'legr'))
    pairs = 0
    for name in (*SPINS, 'h2o'):
        for mode in (('rk2', 'uhf', 'legr') if name == 'h2o' else
                     ('new', 'uhf', 'rjk', 'uk', 'fix')):
            e = {k: data[f'{mode}-{name}-{k}']['energy'] for k in CONDITIONS}
            assert abs(e['scs']-e['bare']) > 1.e-6
            if mode in ('fix', 'legr'):
                assert abs(e['small']-e['bare']) > 1.e-3
                continue
            for k in ('kappa', 'small', 'large', 'sigma', 'sigma2'):
                assert abs(e[k]-e['bare']) < 2.e-10
                pairs += 1
    for name in ('nh2', 'o2'):
        assert abs(data[f'core-{name}-bare']['energy']-data[f'core-{name}-small']['energy']) < 2.e-10
        pairs += 1
    for a, b, name in [('rk2', 'legr', 'h2o'), ('uk', 'legu', 'nh2')]:
        assert abs(data[f'{a}-{name}-bare']['energy']-data[f'{b}-{name}-bare']['energy']) < 2.e-9
        assert abs(data[f'{a}-{name}-small']['energy']-data[f'{b}-{name}-small']['energy']) > .1
    return pairs


def omitted_terms(model, r):
    """Diagnostic variations of Y and the overlap multiplier on exported MOs."""
    orbital = weighted = 0.
    for n, u, f, p, c in zip(model.nocc, r['u'], r['fock'], r['p'], r['c']):
        off = f.copy()
        off[:n, :n] = off[n:, n:] = 0.
        x = off @ p
        orbital += 2*u @ (x-x.T) @ u.T
        weighted += c @ (x+x.T) @ c.T
    # Replace W by W - weighted. W multiplies -dS in a nuclear derivative.
    ds = model._scf.nuc_grad_method().get_ovlp(model.mol)
    change = 2*np.array([np.einsum('xij,ij->x', ds[:, a:b], weighted[a:b])
                         for _, _, a, b in model.mol.aoslice_by_atom()])
    return orbital, change


def exported(mf, row, kind, frozen, output=None):
    """Check E, density, stationarity and an independent rotation at native C."""
    x = OOMP2(mf, AUX, frozen=frozen, **OPTIONS[kind])
    x._setup()
    c = np.array(row['c'])
    np.testing.assert_allclose(c.T @ x.s1 @ c, np.eye(len(c)), atol=3.e-9, rtol=0)
    r, (g,), _, _ = x._orbital_model([c])
    mask = x._rotations(0)
    drop, change = omitted_terms(x, r)
    da, db = [a[:, :n] @ a[:, :n].T + a @ p @ a.T for a, n, p in
              zip(r['c'], x.nocc, r['p'])]
    k = np.zeros_like(c)
    i = np.unravel_index(np.argmax(abs(g)*mask), g.shape)
    k[i] = 1.
    steps = []
    for h in (-.001, -.0005, .0005, .001):
        v = c @ expm(h*(k-k.T))
        steps.append(x._evaluate([v, v], False)['e_tot'])
    result = dict(energy=abs(r['e_tot']-row['energy']),
                  density=abs(da+db-row['total']).max(), spin=abs(da-db-row['spin']).max(),
                  printed=row['maxgrad'], orbital=abs(g[i]),
                  derivative=abs(g[i]-slope(steps, .0005)),
                  without=abs((g-drop)[mask]).max())
    if output is not None:
        # Diagnostic partial derivative at fixed C with symmetric overlap
        # transport. This is *not* a converged solution of our equations.
        partial = x._nuclear_derivative(r)
        reported, native = output
        rotation = np.array([.5*np.sum(g*np.array(v)) for v in row['rotation']])
        result.update(reported=reported[0, 2], native=native[0], half_step=abs(native[0]-native[1]),
                      partial=partial[0, 2], rotation=rotation[0],
                      chain_error=abs(partial[0, 2]+rotation-native).max(),
                      overlap=change[0, 2], modified_error=abs(partial+change-reported).max())
    return {k: float(v) for k, v in result.items()}


def compare(data, name, gpu=False):
    mf = reference(molecule(name), True)
    device = mf.to_gpu() if gpu else mf
    for mode, tag, nf in [('new', 'ae', 0), ('core', 'fc', 2 if name == 'o2' else 1)]:
        if nf and name == 'h3':
            continue
        g, fd = energies(data, name, tag, True)
        fixed = solve(mf, 'bare', nf, fixed=True)
        fixed_ref = data[f'fixd{tag}-{name}-0']['energy']
        full = MP2(mf, AUX, frozen=nf).run()
        print('fixed', name, tag, json.dumps(dict(
            ref=fixed_ref, energy=fixed.e_tot-fixed_ref, native=g[0, 2],
            slope=fd[0], difference=fixed.gradient()[0, 2]-fd[0], singles=sum(full.e_singles))),
            flush=True)
        if abs(fixed.e_tot-fixed_ref) > 3.e-9 or abs(fixed.gradient()[0, 2]-fd[0]) > 5.e-8:
            raise AssertionError(name)
        for kind in ('bare', 'scs'):
            row = data[f'{mode}-{name}-{kind}']
            out = energies(data, name, tag, False) if kind == 'bare' else None
            err = exported(mf, row, kind, nf, out)
            own = solve(device, kind, nf)
            err.update(optimized=own.e_tot, delta=own.e_tot-row['energy'], residual=own.grad_norm)
            if kind == 'bare':
                err['own_gradient'] = float(own.gradient()[0, 2])
            print('exported', name, tag, kind, json.dumps(err), flush=True)
            if (not all(err[k] < 4.e-8 for k in ('energy', 'density', 'spin', 'derivative',
                                                'without', 'chain_error', 'modified_error')
                        if k in err) or err['orbital'] < 1.e-4 or err['delta'] >= 0.):
                raise AssertionError(err)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=SPINS, default=SPINS)
    args = parser.parse_args()
    if args.write:
        write(args.write)
    else:
        archive = collect(args.read) if args.read else json.loads(PATH.read_text())
        rows = archive['cases']
        print(len(rows), 'inputs,', audit(rows), 'regularization controls on RIJKMP2')
        if args.save:
            args.save.write_text(serialize(archive))
        for case in args.cases:
            compare(rows, case, args.gpu)
