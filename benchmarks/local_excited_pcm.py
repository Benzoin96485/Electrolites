"""Local STEOM-CCSD in C-PCM against ORCA 7.0.0, and truncation errors.

    python -m benchmarks.local_excited_pcm                # compare with stored values
    python -m benchmarks.local_excited_pcm --errors       # our truncation errors, no ORCA data
    python -m benchmarks.local_excited_pcm --write DIR    # ORCA inputs, run calc.inp > calc.out
    python -m benchmarks.local_excited_pcm --read DIR     # store the ORCA energies

'full' switches every truncation off in our code and sets the ORCA thresholds
to negligible values. 'default' uses the normal thresholds of each program.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import ao2mo, gto, scf
from scipy.optimize import linear_sum_assignment

from benchmarks.dlpno_pcm import FULL
from benchmarks.steom_env import Cavity
from electrolites import dlpno_pcm, local_ee_pair, local_eom_pair, local_excited_pcm
from electrolites import local_steom_pair, steom, steom_pcm
from electrolites.solvent_corr import Field

PATH = Path(__file__).parent/'data'/'local_excited_pcm_orca7.json'
EPS, INDEX = 80.151, 1.3328
GEOMETRY = {
    'water': 'O 0 0 0\nH 0 .757 .587\nH .015 -.757 .587\n',
    # the same molecule with another order of the atoms
    'water2': 'O 0 0 0\nH .015 -.757 .587\nH 0 .757 .587\n',
    'formaldehyde': 'C 0 0 0\nO 0 0 1.205\nH 0 .9429 -.5876\nH 0 -.9429 -.5876\n',
    'formamide': ('C 0 .42 0\nO 1.19 .25 0\nN -.94 -.56 0\nH -.44 1.43 0\nH -.64 -1.52 0\n'
                  'H -1.92 -.33 0\n')}
METHODS = {'steom': 'STEOM-DLPNO-CCSD', 'bt': 'bt-PNO-STEOM-CCSD', 'eom': 'bt-PNO-EOM-CCSD'}
LEVELS = ('full', 'default')
# 'steom': natural orbitals of the averaged CIS density, because the DLPNO module of
# ORCA ignores explicit counts. 'bt': these numbers of active holes and particles.
ACTIVE = {'water': (3, 2), 'water2': (3, 2), 'formaldehyde': (5, 3), 'formamide': (3, 3)}
NROOTS, EXTRA, THRESH = 4, 10, .005
AUX = 'def2-svp-ri'


def cases():
    for name in GEOMETRY:
        for method in METHODS:
            for level in LEVELS:
                if (method == 'steom' and name != 'water2') or (
                        level == 'full' and (method != 'eom' or name in ('water', 'formaldehyde'))):
                    yield name, method, level


def inputs():
    for name, method, level in cases():
        for env in ('vac', 'pcm'):
            opts = [f'NRoots {NROOTS}', 'DTol 1e-8', 'DoTriplet true']
            if method == 'steom':
                opts += ['DoCISNat true', f'OThresh {THRESH}', f'VThresh {THRESH}']
            if method == 'bt':
                nh, npart = ACTIVE[name]
                opts += ['DoCISNat false', f'NActIP {nh}', f'NActEA {npart}']
            if method != 'eom':
                opts += ['DoRootWise true', 'DoSimpleDens true']
            if level == 'full':
                opts += [f'TCut{k} 1e-12' for k in ('PNO', 'PNOSingles', 'Pairs', 'MKN', 'DO',
                                                    'CPAO', 'CMO')]
                opts += ['DLPNOLINEAR true', 'NEWDOMAINS true']
            if env == 'pcm':
                opts.append('DoSolv true')
            block = '\n '.join(opts)
            yield f'{name}-{method}-{level}-{env}', (
                f'! RHF {METHODS[method]} def2-SVP def2-SVP/C NoAutoStart VeryTightSCF NoSym NoRI'
                f'{" CPCM(water)" if env == "pcm" else ""}\n%maxcore 4000\n%mdci\n {block}\nend\n'
                f'* xyz 0 1\n{GEOMETRY[name]}*\n')


def write(folder):
    for key, text in inputs():
        (folder/key).mkdir(parents=True, exist_ok=True)
        (folder/key/'calc.inp').write_text(text)


def read(folder):
    """Energies of completed ORCA 7.0.0 runs: SCF, CCSD, roots and fast solvent shifts."""
    out = {}
    for key, text in inputs():
        if (folder/key/'calc.inp').read_text() != text:
            raise ValueError(f'{key}: input mismatch')
        log = (folder/key/'calc.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in log or not re.search(r'Program Version\s+7\.0\.0', log):
            raise RuntimeError(f'{key}: needs a completed ORCA 7.0.0 output')
        row = dict(scf=float(re.findall(r'E\(0\)\s+\.\.\.\s+([-.\d]+)', log)[-1]))
        root = r'IROOT=\s+\d+:\s+([-.\d]+) au.*'
        if '-eom-' not in key:
            row['active'] = [int(re.search(f'Final no active {x} roots:\\s+(\\d+)', log)[1])
                             for x in ('IP', 'EA')]
            row['cis'] = [float(x) for x in re.findall(r'^STATE\s+\d+:\s+E=\s+([.\d]+) au', log,
                                                       re.M)][:2*NROOTS]
            for spin, two in (('singlet', '0'), ('triplet', '2')):
                row[spin] = [float(x) for x in re.findall(root+rf'<S\*\*2> =\s+{two}\.', log)]
        else:
            # printed twice, and without triplets in spite of DoTriplet
            found = [float(x) for x in re.findall(root, log)]
            if found[:NROOTS] != found[NROOTS:]:
                raise ValueError(f'{key}: unexpected list of roots')
            row['singlet'] = found[:NROOTS]
        tables = log.split("Contributions of the 'fast' term to the solvent shift")[1:]
        for spin, table in zip(('singlet', 'triplet'), tables):
            lines = re.findall(r'^\s+\d+:\s+(-?\d\.\d+)', table.split('-'*60)[1], re.M)
            row[spin+'_shift'] = [float(x) for x in lines][:NROOTS]
        if any(len(x) != NROOTS for s, x in row.items() if s.startswith(('singlet', 'triplet'))):
            raise ValueError(f'{key}: incomplete list of roots')
        out[key] = row
    return out


def reference(name, env):
    mol = gto.M(atom=GEOMETRY[name], basis='def2-svp', verbose=0)
    mf = scf.RHF(mol)
    if env == 'pcm':
        cavity = Cavity(mol)
        cavity.eps = EPS
        mf = mf.PCM(cavity)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def ground(mf, level, **options):
    """DLPNO-CCSD with the PNO level or the truncations of one row."""
    opts = dict(FULL if level == 'full' else {}, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9,
                auxbasis=AUX, pno='tight' if level == 'tight' else 'normal', **options)
    if getattr(mf, 'with_solvent', None) is not None:
        return dlpno_pcm.kernel(mf, 'ptes-half', **opts)
    solver = dlpno_pcm._Closed(mf, triples=None, **opts)     # the localization of the solvated runs
    solver.kernel()
    return solver


def excited(mf, source, method, active=None):
    """{spin: (energies, optical shifts)} with EXTRA more roots, and the active space."""
    solvent = getattr(mf, 'with_solvent', None) is not None
    opts = dict(active=active) if active else dict(average='both', othresh=THRESH, vthresh=THRESH)
    ref = None if solvent else local_eom_pair.from_dlpno(source)
    count = None
    if method != 'eom':
        opts.update(mode='projected', conv_tol=1e-9, full=method == 'bt')
        m = (local_excited_pcm.prepare(source, NROOTS, **opts) if solvent
             else local_steom_pair.prepare(ref, NROOTS, **opts))
        inner = m.model if solvent else m
        count = [inner.active_occ.shape[1], inner.active_vir.shape[1]]
    out = {}
    for triplet in (False, True)[:1 if method == 'eom' else 2]:
        if method == 'eom':
            m = (local_excited_pcm.excitations(source, triplet=triplet, mode='projected') if solvent
                 else local_ee_pair.Problem(ref, triplet=triplet, mode='projected'))
            r = m.solve((m.model if solvent else m).full_space(), NROOTS+EXTRA)
        else:
            r = m.solve(NROOTS+EXTRA, triplet=triplet)
        shift = m.shifts(r, INDEX**2) if solvent else 0.*r.energies
        out['triplet' if triplet else 'singlet'] = np.array([r.energies, shift])
    return out, count


def response_orbitals(mf):
    """CIS energies and active orbitals with the static linear response in the singlets."""
    c, e, field = mf.mo_coeff, mf.mo_energy, Field(mf)
    nocc, core = mf.mol.nelectron//2, local_core(mf.mol)
    o, v = c[:, core:nocc], c[:, nocc:]
    shape = no, nv = o.shape[1], v.shape[1]
    n = no*nv
    j = ao2mo.kernel(mf.mol, (o, v, o, v), compact=False).reshape(n, n)
    k = ao2mo.kernel(mf.mol, (o, o, v, v), compact=False).reshape(no, no, nv, nv)
    h = np.diag((e[None, nocc:]-e[core:nocc, None]).ravel())-k.transpose(0, 2, 1, 3).reshape(n, n)
    b = np.array([(o.T @ field.linear(np.outer(o[:, i], v[:, a])) @ v).ravel()
                  for i, a in np.ndindex(shape)])
    w, x = zip(*(np.linalg.eigh(m) for m in (h+2*j+2*b, h)))
    vectors = [u[:, :NROOTS].T.reshape(NROOTS, *shape) for u in x]
    (qo, _), (qv, _) = steom._natural_active(vectors, THRESH, THRESH)
    return np.concatenate([u[:NROOTS] for u in w]), (qo, qv)


def match(x, e, shift):
    """Columns of x = (energies, shifts) assigned to given roots. Programs skip some roots."""
    cost = abs(x[0]-np.asarray(e)[:, None])+abs(x[1]-np.asarray(shift)[:, None])
    return x[:, linear_sum_assignment(cost)[1]]


def line(label, x):
    print(f'    {label:34s}', *(f'{1e6*y:9.1f}' for y in x), flush=True)


def compare():
    data = json.loads(PATH.read_text())
    print('This work - ORCA in micro-Eh, by root.')
    scfs, states = {}, {}
    for name, method, level in cases():
        print(f'{name}, {METHODS[method]}, {level}')
        for env in ('vac', 'pcm'):
            if (name, env) not in scfs:
                scfs[name, env] = reference(name, env)
            mf = scfs[name, env]
            if (name, level, env) not in states:
                states[name, level, env] = ground(mf, level)
            orca = data[f'{name}-{method}-{level}-{env}']
            print(f'  {env}: E(SCF) {1e6*(mf.e_tot-orca["scf"]):.3f}')
            choices = {'': ACTIVE[name] if method == 'bt' else None}
            if method == 'steom' and env == 'pcm':
                cis, active = response_orbitals(mf)
                line('CIS with static solvent response', cis-orca['cis'])
                choices[' with the orbitals of this CIS'] = active
            for label, active in choices.items():
                got, count = excited(mf, states[name, level, env], method, active)
                if count:
                    print(f'   active space{label}: {count}, ORCA {orca["active"]}')
                for spin, x in got.items():
                    other = orca.get(spin+'_shift', [0.]*NROOTS)
                    e, shift = match(x, orca[spin], other)
                    line(f'{spin} w0', e-orca[spin])
                    if env == 'pcm':
                        line('optical shift', shift-other)
            if env == 'pcm':
                for spin in got:
                    line(f'{spin} optical shift, ORCA', orca[spin+'_shift'])


def errors():
    """Errors of the local approximations relative to canonical RI-STEOM-CCSD, fixed active space."""
    for name, active in ACTIVE.items():
        if name == 'water2':
            continue
        err = {}
        for env in ('vac', 'pcm'):
            mf = reference(name, env)
            if env == 'pcm':
                c = steom_pcm.CCSD(mf, 'ptes-half', frozen=local_core(mf.mol), auxbasis=AUX).run()
                ref = steom_pcm.prepare(c, active=active)
            else:
                from pyscf import df
                from pyscf.cc import dfccsd
                c = dfccsd.RCCSD(mf, frozen=local_core(mf.mol))
                c.with_df = df.DF(mf.mol, AUX)
                c.run(conv_tol=1e-10, conv_tol_normt=1e-8)
                ref = steom.prepare(c, active=active)
            for level in ('normal', 'tight'):
                got = excited(mf, ground(mf, level), 'steom', active)[0]
                for spin, x in got.items():
                    x = x[:, :NROOTS]
                    r = ref.solve(NROOTS, triplet=spin == 'triplet')
                    s = steom_pcm.shifts(ref, r, INDEX**2) if env == 'pcm' else np.zeros(NROOTS)
                    err[level, spin, env] = x-np.array([r.energies, s])
        print(f'{name}, active {active}: error of the local method in micro-Eh')
        for level in ('normal', 'tight'):
            for spin in ('singlet', 'triplet'):
                print(f'  {level}, {spin}')
                vac, pcm = (err[level, spin, env] for env in ('vac', 'pcm'))
                line('w0, vacuum', vac[0])
                line('w0, solution', pcm[0])
                line('change of w0 by the solvent', pcm[0]-vac[0])
                line('optical shift', pcm[1])


def local_core(mol):
    from electrolites.dlpno.setup import count_frozen_core
    return count_frozen_core(mol)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--read', type=Path)
    mode.add_argument('--errors', action='store_true')
    a = p.parse_args()
    if a.write:
        write(a.write)
    elif a.read:
        PATH.write_text(json.dumps(read(a.read), indent=1)+'\n')
    elif a.errors:
        errors()
    else:
        compare()
