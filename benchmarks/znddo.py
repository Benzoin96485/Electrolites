"""Reproduce ZNDDO reference decks, re-extract ORCA 7.0.0, or replay locally.

The default replay requires only the small text archive. Occupied orbitals
from PrintMOs track the reference determinant when alternate branches exist.
--free also reports unconstrained SCF with the standard initial density.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from benchmarks.nddo import packed
from electrolites._population import host
from electrolites.znddo import ZNDDO

ARCHIVE = Path(__file__).with_name('data')/'znddo.json'
BOHR = .5291772083
_ORDER = {1: [0], 4: [0, 3, 1, 2], 9: [6, 7, 5, 8, 4, 0, 3, 1, 2]}


def molecule(spec):
    xyz, charge, spin = spec
    atoms = [(s, np.array(c, float)/BOHR) for s, *c in (x.split() for x in xyz.split(';'))]
    return gto.M(atom=atoms, unit='bohr', basis='sto-3g', charge=charge, spin=spin, verbose=0)


def model(data, key, backend='cpu'):
    variant, name, *flags = key.split('_')
    options = {}
    if 'beta' in flags:
        options['parameters'] = {'C': {'betas': 20.}} if name == 'co' else {'Fe': {'betad': 26.}}
    if 'ndopi' in flags:
        options['pp_pi'] = .8
    return ZNDDO(molecule(data['molecules'][name]), 'ZNDDO/'+variant, backend=backend, **options)


def _path(key):
    variant, name, *flags = key.split('_')
    return '_'.join(['z', 'znddo'+variant, name, 'hc']+flags)


def _deck(data, key):
    variant, name, *flags = key.split('_')
    xyz, charge, spin = data['molecules'][name]
    job = ' NoFrozenCore' if 'cis' in flags or 'xn' in flags else ' EnGrad'
    atoms = xyz.split(';')
    if 'fd' in flags:
        job = ''
        line = atoms[1].split()
        line[-1] = f'{float(line[-1])+float(flags[-1])*BOHR:.15f}'
        atoms[1] = ' '.join(line)
    inp = (f'! ZNDDO/{variant} VeryTightSCF{job} PrintBasis PrintMOs\n'
           '%output\nPrint[P_Overlap] 1\nPrint[P_HCore] 1\nend\n')
    if key in data['overrides']:
        inp += '%ndoparas\n'+data['overrides'][key]+'\nend\n'
    if 'cis' in flags:
        inp += '%cis\n NRoots 4\nend\n'
    if 'xn' in flags:
        inp += f'%cis\n NRoots {flags[-1]}\n MaxDim 30\n ETol 1e-10\n RTol 1e-8\nend\n'
    if 'tight' in flags:
        inp += ('%scf\n ConvCheckMode 0\n TolE 1e-12\n TolG 2e-8\n TolErr 1e-8\n'
                ' TolMaxP 1e-8\n TolRMSP 1e-9\n MaxIter 500\nend\n')
    return inp+f'* xyz {charge} {spin+1}\n'+'\n'.join(atoms)+'\n*\n'


def _matrices(out, mf):
    """Pack printed H and occupied MO columns in ORCA AO order, scaled by 1e6."""
    n = mf.nao
    lines = out.split('ONE ELECTRON MATRIX (AU)')[1].splitlines()[2:]
    hcore = np.zeros((n, n))
    for i in range(0, n, 6):
        k = min(n-i, 6)
        hcore[:, i:i+k] = [r.split()[1:1+k] for r in lines[1:1+n]]
        lines = lines[1+n:]
    if not np.allclose(hcore, hcore.T, atol=1e-6):
        raise ValueError('asymmetric printed Hamiltonian')
    packed_h = np.rint(hcore[np.tril_indices(n)]*1e6).astype(int).tolist()
    return packed_h, _occupied(out, mf)


def _occupied(out, mf):
    """Occupied MO columns in ORCA AO order, scaled by 1e6."""
    n = mf.nao
    lines = out.split('MOLECULAR ORBITALS (')[1].splitlines()[2:]
    occupied = []
    for no in mf._occupied:
        while not lines[0].strip():
            lines = lines[1:]
        coeff = np.zeros((n, n))
        occ = []
        for i in range(0, n, 6):
            k = min(n-i, 6)
            occ.extend(map(float, lines[2].split()))
            coeff[:, i:i+k] = [r.split()[2:2+k] for r in lines[4:4+n]]
            lines = lines[4+n:]
        if not np.array_equal(occ, mf._fac*(np.arange(n) < no)):
            raise ValueError('unexpected MO occupations')
        occupied.append(np.rint(coeff[:, :no].ravel()*1e6).astype(int).tolist())
    return occupied


def _extract(data, key, folder):
    text = (folder/'calc.out').read_text()
    if (folder/'calc.inp').read_text() != _deck(data, key) or 'Program Version 7.0.0' not in text:
        raise ValueError(f'unexpected input or version in {folder}')
    if 'ORCA TERMINATED NORMALLY' not in text:
        if 'available for this element - Aborting the run' in text:
            return {'failure': 'unsupported'}
        if 'the SCF has not converged' in text:
            return {'failure': 'SCF'}
        raise ValueError(f'calculation failed in {folder}')
    e = float(re.findall(r'Total Energy\s*:\s+([-0-9.]+)', text)[-1])
    if '_fd_' in key:
        return {'energy': e}
    if '_cis' in key or '_xn_' in key:
        table = text.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[1]
        rows = [x.split() for x in table.splitlines()[5:9]]
        states = re.findall('^STATE .*', text, re.M)[:4]
        if len(states) != 4 or len(rows) != 4:
            raise ValueError(f'incomplete CIS in {folder}')
        return {'energy': e, 'states': states, 'ev': [float(x[3]) for x in rows],
                'osc': [float(x[6]) for x in rows]}
    mf = model(data, key)
    rows = (folder/'calc.engrad').read_text().splitlines()
    n = mf.mol.natm
    if int(rows[3]) != n or abs(e-float(rows[7])) > 2e-10:
        raise ValueError(f'inconsistent engrad in {folder}')
    hcore, occupied = _matrices(text, mf)
    result = {'energy': e, 'gradient': list(map(float, rows[11:11+3*n])),
              'hcore': hcore, 'occupied': occupied}
    if key in ('1_znh2', '1_znh2b', '1_znh2_tight'):
        result['scf'] = re.findall(r'^  Last .*Tolerance .*', text, re.M)[-5:]
    if key in ('1_zcatom', '2_zcatom', '1_ti', '2_ti', '1_znh2', '1_znh2_tight'):
        block = text.split('ORBITAL ENERGIES\n')[1].split('MOLECULAR ORBITALS (')[0]
        rows = [line.rstrip() for line in block.splitlines() if re.match(r'^\s*\d+\s', line)]
        if len(rows) != mf.nao*len(mf._occupied):
            raise ValueError(f'incomplete orbital spectrum in {folder}')
        result['orbitals'] = rows
    return result


def determinant(mf, row):
    """Rotate printed occupied subspaces to orthonormal native valence orbitals."""
    order = [s.start+k for a, s in zip(mf._atoms, mf._slices) for k in _ORDER[a.nbf]]
    p = []
    for values in row['occupied']:
        c = np.array(values).reshape(mf.nao, -1)[np.argsort(order)]*1e-6
        if not np.allclose(c.T @ c, np.eye(c.shape[1]), atol=1e-5):
            raise ValueError('non-orthonormal occupied space')
        q = np.linalg.qr(c)[0]
        p.append(q @ q.T)
    return (np.array(p) if mf.unrestricted else 2*p[0]), order


def _displaced(data, key, backend, dm, step, *, frozen=False, index=(1, 2)):
    def energy(h):
        new = model(data, key, backend)
        xyz = new.mol.atom_coords()
        xyz[index] += h
        new.reset(new.mol.set_geom_(xyz, unit='bohr', inplace=False))
        return new.energy_tot(dm) if frozen else new.kernel(dm, mom=True)

    return (energy(step)-energy(-step))/(2*step)


def replay(data, backend='cpu', *, verbose=False, free=False, scan=False):
    rows, errors = data['results'], {}
    unsupported, failed, missed = [], [], []

    def report(label, key, value):
        value = float(abs(value))
        if not np.isfinite(value):
            raise ValueError(f'{key}: nonfinite {label}')
        errors.setdefault(label, {})[key] = value
        if verbose:
            print(f'{key:28s} {label:32s} {value:.8e}', flush=True)

    for key, row in rows.items():
        if 'failure' in row:
            if row['failure'] == 'SCF':
                failed.append(key)
                continue
            try:
                model(data, key)
            except ValueError as exc:
                if 'no validated ZNDDO parameters' not in str(exc):
                    raise
                unsupported.append(key)
                continue
            raise AssertionError(f'{key}: silently used unsupported parameters')
        if 'occupied' not in row:
            continue
        mf = model(data, key, backend)
        seed, order = determinant(mf, row)
        h = host(mf.get_hcore())[np.ix_(order, order)][np.tril_indices(mf.nao)]
        report('hcore', key, abs(h-np.array(row['hcore'])*1e-6).max())
        if free:
            try:
                report('free.energy', key, mf.kernel()-row['energy'])
            except RuntimeError:
                missed.append(key)
        prefix = 'loose.' if key == '1_znh2b' else 'control.' if key.endswith('_control') else ''
        report(prefix+'frozen', key, mf.energy_tot(seed)-row['energy'])
        mf.kernel(seed, mom=True)
        report(prefix+'energy', key, mf.e_tot-row['energy'])
        g = mf.gradient()
        report(prefix+'gradient', key, abs(g.ravel()-row['gradient']).max())
        if len(key.split('_')) > 2:
            continue
        dm = mf.make_rdm1()
        if key+'_fd_+0.0001' in rows:
            estimate = _displaced(data, key, backend, dm, .01, frozen=True)
            report('frozen.0.01_vs_engrad', key, estimate-row['gradient'][5])
            relaxed = _displaced(data, key, backend, dm, .0001)
            report('relaxed.0.0001_vs_analytic', key, relaxed-g[1, 2])
            if scan:
                reference = np.array(row["gradient"]).reshape(g.shape)
                for h in (.005, .01, .02):
                    numerical = np.array([
                        _displaced(data, key, backend, dm, h, frozen=True, index=ix)
                        for ix in np.ndindex(g.shape)]).reshape(g.shape)
                    report(f"full_frozen.{h}_vs_engrad", key, abs(numerical-reference).max())
        for suffix in ('_fd_', '_tight_fd_'):
            for size in ('0.001', '0.0001', '0.00001'):
                if key+suffix+'+'+size in rows:
                    minus, plus = [rows[key+suffix+s+size]['energy'] for s in ('-', '+')]
                    report('orca'+suffix+size, key, (plus-minus)/(2*float(size))-g[1, 2])
        if key+'_cis' not in rows:
            continue
        cis = mf.cis(4)
        for tag in ('cis', 'xn_8', 'xn_16', 'xn_40', 'xn_122'):
            spec = rows.get(key+'_'+tag)
            if spec is None:
                continue
            if abs(spec['energy']-row['energy']) > 1e-8:
                raise ValueError(f'{key}: different CIS reference determinant')
            exc = np.array(spec['ev'])/27.2113834
            report(tag+'.root', key, abs(exc-cis.energies).max())
            last_osc = np.array(spec['osc'])
            report(tag+'.osc', key, abs(last_osc-cis.oscillator_strengths).max())
            if mf.unrestricted:
                ss = [float(x.split('<S**2> =')[1].split()[0]) for x in spec['states']]
                report(tag+'.spin', key, abs(ss-cis.spin_square).max())
        report("largest_request.root", key, abs(exc-cis.energies).max())
        report("largest_request.osc", key, abs(last_osc-cis.oscillator_strengths).max())
    print(f'{len(unsupported)} unsupported inputs, {len(failed)} ORCA SCF failures')
    if free:
        alt = [k for k, v in errors['free.energy'].items() if v > 1e-5]
        print(f'Free SCF: {len(missed)} failed {missed}, {len(alt)} with |ΔE| > 10 µEh {alt}')
    for label, cases in sorted(errors.items()):
        worst = max(cases, key=cases.get)
        print(f'{label:32s} {len(cases):3d}  max {cases[worst]:.7e}  {worst}')
    # Loose SCF, missed CIS roots and external spin diagnostics are reported
    # separately. See the independent tests and analysis in M6_ZNDDO.md.
    limits = {'hcore': 6e-7, 'energy': 8e-6, 'gradient': 2.1e-4, 'control.energy': 2e-8,
              'relaxed.0.0001_vs_analytic': 3e-8, 'frozen.0.01_vs_engrad': 2e-6,
              'largest_request.root': 5e-6}
    for label, limit in limits.items():
        if max(errors[label].values()) > limit:
            raise AssertionError(f'{label} exceeds {limit}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--free', action='store_true')
    parser.add_argument('--scan', action='store_true', help='all-atom fixed-density differences')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.archive.read_text())
    if args.inputs:
        for key in data['results']:
            folder = args.inputs/_path(key)
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(_deck(data, key))
    elif args.extract:
        if not args.output:
            parser.error('--extract requires --output')
        for key in data['results']:
            data['results'][key] = _extract(data, key, args.extract/_path(key))
        with args.output.open('x') as f:
            for line in packed(data):
                print(line, file=f)
    else:
        replay(data, args.backend, verbose=args.verbose, free=args.free, scan=args.scan)


if __name__ == '__main__':
    main()
