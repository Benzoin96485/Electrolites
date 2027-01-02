"""Compare ECP optical operators with complete ORCA 7 all-orbital calculations."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks.stda_ecp import run
from electrolites import ops, soc_td
from electrolites._population import array_module, host

DATA = Path(__file__).with_name('data')/'ecp_current_orca7.json'
CASES = {
    'iooh': 'I 0 0 0; O .2 0 1.89; O 1.36 .43 2.58; H 1.12 1.31 2.95',
    'te2h2': 'Te 0 0 .1; Te .1 .2 2.78; H .9 1.21 -.13; H 1.17 -.92 3.05',
    'hi': 'I .17 .08 .04; H .24 .04 1.68',
    'chfcli': 'C 0 0 .1; F .8 .8 .91; Cl -1.06 -1.04 1.13; I 1.2 -1.25 -1.14; H -.63 .65 -.56',
}


def inputs(names):
    ref = json.loads((DATA.parent/'ops_orca7.json').read_text())['cases']
    header = ref['water-o-rhf-tda-valence']['input'].split('* xyz')[0]
    for name in names:
        for tda in (True, False):
            prefix = header.replace('TDA true', 'TDA '+str(tda).lower())
            key = name+('_tda' if tda else '_td')
            yield key, prefix+'* xyz 0 1\n'+CASES[name].replace('; ', '\n')+'\n*\n'


def collect(root, names):
    cases = {}
    for key, deck in inputs(names):
        folder = root/key
        raw = (folder/'calc.out').read_text()
        if (deck != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in raw
                or 'ORCA TERMINATED NORMALLY' not in raw
                or 'Def2-ECP (replacing 28 core electrons' not in raw):
            raise ValueError(f'incomplete input or output in {folder}')

        def rows(label):
            table = '\n'.join(raw.split(label, 1)[1].splitlines()[:11])
            found = re.findall(r'^ +0-1A +-> +\d+-1A +(.*)$', table, re.M)
            if len(found) != 5:
                raise ValueError(f'missing {label}')
            return np.array([list(map(float, s.split())) for s in found[:5]])

        length, velocity, cd, cdv = [rows(f'{mode} SPECTRUM VIA TRANSITION {gauge} DIPOLE')
                                     for mode in ('ABSORPTION', 'CD')
                                     for gauge in ('ELECTRIC', 'VELOCITY')]
        second = rows('QUADRUPOLE SPECTRUM (Origin Independent, Velocity)')
        wave = rows('ABSORPTION SPECTRUM VIA FULL SEMI-CLASSICAL')
        if any(not np.array_equal(r[:, 0], length[:, 0]) for r in (velocity, cd, cdv, second, wave)):
            raise ValueError('mismatched transition energies')
        point = re.findall(r'Position of electric origin +\.\.\. +([-\.\d ]+)$', raw, re.M)[-1]
        e = float(re.search(r'E\(SCF\) += +(-?\d+\.\d+) Eh', raw)[1])
        cases[key] = dict(input=deck, origin=list(map(float, point.split())), scf=e,
                          energy_ev=length[:, 0].tolist(), f_length=length[:, 3].tolist(),
                          f_velocity=velocity[:, 3].tolist(), R_length_cgs=cd[:, 3].tolist(),
                          R_velocity_cgs=cdv[:, 3].tolist(), f_magnetic=(second[:, 4]*1.e-6).tolist(),
                          f_quadrupole_velocity=(second[:, 5]*1.e-6).tolist(),
                          f_second_velocity=second[:, 6].tolist(), f_semiclassical=wave[:, 3].tolist())
    return cases


def response(key, gpu=False):
    name, model = key.split('_')
    atoms = CASES[name]
    mol = gto.M(atom=atoms, basis='def2-svp', parse_arg=False, verbose=0,
                ecp={s: 'def2-svp' for s in ('I', 'Te') if s in atoms})
    mf = scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.max_cycle, mf.diis_space = 150, 12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{key} SCF did not converge')
    td = mf.TDA() if model == 'tda' else mf.TDHF()
    td.nstates = 5
    # Use an explicit symmetric eigenproblem for near-degenerate roots.
    # Check its vectors against the independent matrix-free action too.
    a, b = (mf.to_cpu() if gpu else mf).TDHF().get_ab()
    no, nv = a.shape[:2]
    n = no*nv
    xp = array_module(mf.mo_coeff)
    tda = model == 'tda'
    e, x, y = soc_td._diagonalize(xp.asarray(a.reshape(n, n)), xp.asarray(b.reshape(n, n)),
                                  tda, td.nstates, xp, 1.e-9)
    z = x.T if tda else xp.hstack((x.T, y.T))
    action = td.gen_vind()[0]
    td.converged = host(abs(action(z)-e[:, None]*z).max(axis=1)) < 1.e-8
    td.e = e
    td.xy = [(c.reshape(no, nv)/np.sqrt(2.), 0 if tda else y[:, i].reshape(no, nv)/np.sqrt(2.))
             for i, c in enumerate(x.T)]
    return td


def compare(key, ref, gpu=False):
    td = response(key, gpu)
    origin = np.asarray(ref['origin'])
    results = {}
    for path in (None, 'center', 'straight'):
        if path is None:
            # Reuse the validated valence response and switch off only
            # the nonlocal terms. Expose this control only in the benchmark.
            no, nmo, point, utda = ops._check(td, origin, 1.e-6, True, False, 110, scalar_ecp=True)
            states = ops._all_orbitals(td, no, nmo, utda, 1.e-6)
            out = ops._sticks(td, states, point, True, False, 110)
        else:
            out = ops.analyze(td, origin=origin, ecp_path=path)
        delta = {k: float(abs(out[k]-ref[k]).max()) for k in ref.keys() & out.keys() if k != 'origin'}
        delta.update(scf=float(abs(td._scf.e_tot-ref['scf'])))
        results[path or 'canonical'] = delta
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--save', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('names', nargs='*')
    opt = p.parse_args()
    if opt.orca:
        run(opt.root, opt.orca, opt.jobs, inputs(opt.names or CASES))
    names = opt.names or CASES
    ref = collect(opt.root, names) if opt.root else json.loads(DATA.read_text())
    if opt.save:
        opt.save.write_text(json.dumps(ref, indent=1, allow_nan=False)+'\n')
    for key, _ in inputs(names):
        for path, error in compare(key, ref[key], opt.gpu).items():
            print(key, path, error, flush=True)
