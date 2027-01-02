"""Ligand 1s windows and excited-state transitions in scalar ECP systems."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.ecp_current import CASES
from electrolites import xas
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'ecp_transient_orca7.json'
SYSTEMS = {
    'hio': ('I 0 0 0; O .13 0 1.91; H .85 .31 2.32', 0),
    'iooh': (CASES['iooh'], 0),
    'io': ('I .22 .4 .1; O .36 .25 1.95', 1),
    'teo': ('Te .04 .1 -.2; O .1 -.3 1.62', 2),
}


def inputs():
    ref = json.loads((DATA.parent/'ops_orca7.json').read_text())['cases']
    template = ref['water-o-rhf-tda']['input'].split('* xyz')[0]
    for name, (atom, spin) in SYSTEMS.items():
        for mode in (('tda', 'td', 'loc0', 'loc1') if name == 'iooh' else ('tda', 'td')):
            tda = mode != 'td'
            head = template.replace('TDA true', 'TDA '+str(tda).lower())
            extra = ''
            if spin:
                head = head.replace('RHF', 'UHF').replace('  Triplets false\n', '')
                extra = '  OrbWin[1] = 0,0,-1,-1\n'
            if mode.startswith('loc'):
                i = mode[-1]
                head = head.replace('0,0,-1,-1', f'{i},{i},-1,-1')
                extra += '  XASLoc[0] = 0,1\n'
            if tda:
                extra += '  DoTrans All\n'
            elif not spin:
                # Avoid repeated restarts once the subspace fills the O 1s window.
                head = head.replace('ETol 1.e-12', 'ETol 1.e-4').replace('RTol 1.e-9', 'RTol 5.e-7')
            head = head.replace('  DoFullSemiclassical true\n', extra)
            yield name+'_'+mode, head+f'* xyz 0 {spin+1}\n'+atom.replace('; ', '\n')+'\n*\n'


def repeats():
    for name, deck in inputs():
        if name in ('io_tda', 'io_td'):
            for n in ((5, 6, 8, 12, 16) if name == 'io_tda' else (6, 8, 12, 16)):
                yield name+str(n), deck.replace('NRoots 5', f'NRoots {n}').replace('  DoTrans All\n', '')
        if name in ('io_tda', 'teo_tda'):
            for origin, point in [('zero', '0.,0.,0.'), ('shift', '0.7,-0.9,0.6')]:
                block = f'%elprop\n  Origin {point}\nend\n'
                yield name+origin, deck.replace('* xyz', block+'* xyz')
        if name in ('hio_td', 'iooh_td'):
            precise = deck.replace('NRoots 5', 'NRoots 10').replace('ETol 1.e-4', 'ETol 1.e-12')
            yield name+'10', precise.replace('RTol 5.e-7', 'RTol 1.e-9').replace('MaxIter 180', 'MaxIter 24')


def run(root, orca, jobs, tasks):
    def compute(item):
        key, deck = item
        folder = root/key
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(deck)
        with (folder/'calc.out').open('w') as f:
            subprocess.run([orca.resolve(), 'calc.inp'], cwd=folder, stdout=f,
                           stderr=subprocess.STDOUT, check=True)
        print(key, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(compute, tasks))


def collect(root, tasks):
    cases = {}
    for key, deck in tasks:
        folder = root/key
        raw = (folder/'calc.out').read_text()
        if (deck != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in raw
                or 'ORCA TERMINATED NORMALLY' not in raw
                or 'Def2-ECP (replacing 28 core electrons' not in raw):
            raise ValueError(f'incomplete input or output in {folder}')
        point = re.findall(r'Position of electric origin +\.\.\. +([-\.\d ]+)$', raw, re.M)[-1]
        e = float(re.search(r'E\(SCF\) += +(-?\d+\.\d+) Eh', raw)[1])
        ref = cases[key] = dict(input=deck, origin=list(map(float, point.split())), scf=e)
        nroots = int(re.search(r'NRoots (\d+)', deck)[1])
        for transient in ([False, True] if 'DoTrans All' in deck else [False]):
            out = ref.setdefault('transient', {}) if transient else ref
            pairs = []
            for gauge in ('electric', 'velocity'):
                label = ('TRANSIENT ' if transient else '')+'ABSORPTION SPECTRUM VIA TRANSITION '
                text = raw.split(label+gauge.upper()+' DIPOLE', 1)[1]
                count = nroots*(nroots-1)//2 if transient else nroots
                table = '\n'.join(text.splitlines()[:count+5])
                rows = re.findall(r'^ +(\d+)-\d+A +-> +(\d+)-\d+A +(.*)$', table, re.M)
                index = [(int(i), int(j)) for i, j, _ in rows]
                if (len(index) != count or len(set(index)) != count or (pairs and index != pairs)
                        or (not transient and index != [(0, i+1) for i in range(nroots)])):
                    raise ValueError(f'missing or mismatched lines in {key}')
                pairs = index
                vals = [list(map(float, s.split())) for _, _, s in rows]
                energies = [v[0] for v in vals]
                if out.setdefault('energy_ev', energies) != energies:
                    raise ValueError(f'mismatched energies in {key}')
                out['f_'+('length' if gauge == 'electric' else gauge)] = [v[3] for v in vals]
            if transient:
                out['pairs'] = [list(pair) for pair in index]
    return cases


def solve(key, gpu=False):
    name, mode = key.split('_')
    atom, spin = SYSTEMS[name]
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', parse_arg=False, verbose=0,
                ecp={s: 'def2-svp' for s in ('I', 'Te') if s in atom})
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.max_cycle, mf.diis_space = 160, 12
    mf.conv_tol, mf.conv_tol_grad = 5.e-13, 3.e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{key} SCF did not converge')
    if name == 'teo':
        # The axial symmetry of the initial guess can conceal a saddle.
        from pyscf.scf.stability import uhf_stability
        for _ in range(3):
            mo, _, stable, _ = uhf_stability(mf, return_status=True, tol=1.e-8)
            if stable and mf.converged:
                break
            mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
        else:
            raise RuntimeError('TeO reference is not internally stable')
    if gpu:
        mf = mf.to_gpu()
    td = mf.TDHF() if mode.rstrip('0123456789') == 'td' else mf.TDA()
    td.nstates = 6 if name == 'io' else 5
    return td


def spectrum(key, td, path, origin, core_fock='orbital'):
    name, mode = key.split('_')
    loc = mode.startswith('loc')
    i = int(mode[-1]) if loc else 0
    window = (i, i, -1, -1)
    if SYSTEMS[name][1]:
        window = (window, window)
    return xas.analyze(td, window, xasloc=(0, 1) if loc else None,
                       core_fock=core_fock if loc else 'projected', origin=origin,
                       transient='all' if (mode in ('tda', 'tdazero', 'tdashift') or loc) else None, ecp_path=path)


def compare(key, ref, gpu=False):
    td = solve(key, gpu)
    results = dict(scf=abs(float(td._scf.e_tot)-ref['scf']))
    if results['scf'] > 1.e-7:
        raise RuntimeError(f'{key} did not reproduce the SCF reference')
    # Explicit one-based root labels for the five-root IO jobs only.
    # Larger native solves recover both lines in the same order as the dense solve.
    n = len(ref['energy_ev'])
    td.nstates = max(td.nstates, n)
    labels = [1, 2, 3, 4, 6] if key.startswith('io_') and n == 5 else list(range(1, n+1))
    results['labels'] = labels
    for path in ('canonical', 'center', 'straight'):
        sticks = spectrum(key, td, path, ref['origin'])
        result = results[path] = {}
        for name in ('energy_ev', 'f_velocity', 'f_length'):
            result[name] = float(abs(sticks[name][np.array(labels)-1]-ref[name]).max())
        if 'transient' in ref:
            s, r = sticks['transient'], ref['transient']
            order = list(zip(s['initial'], s['final']))
            ix = [order.index((labels[i-1], labels[j-1])) for i, j in r['pairs']]
            for name in ('energy_ev', 'f_velocity', 'f_length'):
                result['esa_'+name] = float(abs(s[name][ix]-r[name]).max())
            if 'spin_overlap' in s:
                # Empirical spin-block term from the all-electron controls.
                # These windows begin at the LUMO of each spin.
                mf = td._scf
                a, b = host(mf.make_rdm1())
                with mf.mol.with_common_orig(sticks['origin']):
                    pos = mf.mol.intor_symmetric('int1e_r', comp=3)
                spin = np.einsum('kij,ji->k', pos, a-b)
                sa, sb = s['spin_overlap'].T
                dipole = s['dipole']+(sa-sb)[:, None]*spin
                f = (2./3)*s['energy']*(dipole**2).sum(axis=1)
                result['diagnostic'] = float(abs(f[ix]-r['f_length']).max())
    if '_loc' in key:
        projected = spectrum(key, td, 'canonical', ref['origin'], 'projected')
        results['projected_eV'] = float(abs(projected['energy_ev']-ref['energy_ev']).max())
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--extra', type=Path, help='directory of larger IO runs')
    p.add_argument('--write', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('systems', nargs='*')
    args = p.parse_args()
    if args.orca:
        if args.root is None:
            p.error('--orca requires a fresh --root')
        run(args.root, args.orca, args.jobs, inputs())
        run(args.extra or args.root, args.orca, args.jobs, repeats())
    if args.root:
        data = collect(args.root, inputs())
        data.update(collect(args.extra or args.root, repeats()))
    else:
        data = json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2)+'\n')
    for key in args.systems or data:
        print(key, compare(key, data[key], args.gpu), flush=True)
