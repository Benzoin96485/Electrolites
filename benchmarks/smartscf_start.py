"""Independent AO opening and UHF stability checks. See docs/M1_SMARTSCF_START.md."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy.linalg import expm
from pyscf import ao2mo

from benchmarks.cas_xray import orbitals
from benchmarks.smartscf import ROUGH, reference
from benchmarks.smartscf_orca import decks
from electrolites import smartscf

DATA = Path(__file__).with_name('data') / 'smartscf_start_orca7.json'


def inputs():
    for name, text in decks():
        if name.endswith('-bfgs'):
            key = name[:-5]
            yield key, text.replace('SmartSCF(BFGS)', 'SmartSCF')
            if key == 'rhf':
                yield 'rhf_alias', text.replace('SmartSCF(BFGS)', 'SmartSCF(AODIIS)')
    for key, (atom, _, q, spin) in ROUGH.items():
        xyz = atom.replace('; ', '\n')
        yield key.lower(), f"""! UHF def2-SVP VeryTightSCF NoRI NoCOSX DefGrid3 NoAutoStart SmartSCF
%scf
 MaxIter 100
 TolE 1e-12
 TolG 1e-8
end
* xyz {q} {spin+1}
{xyz}
*
"""


def run(directory, orca):
    for name, text in inputs():
        folder = directory/name
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(text)
        with (folder/'calc.out').open('w') as out:
            subprocess.run([orca, 'calc.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=name != 'feo')
        if name in ('h2', 'n2'):
            with (folder/'conversion.log').open('w') as log:
                subprocess.run([orca.with_name('orca_2json'), 'calc.gbw'], cwd=folder,
                               stdout=log, stderr=subprocess.STDOUT, check=True)


def occupied(mol, folder):
    data = json.loads((folder/'calc.json').read_text())
    if data['ORCA Header']['Version'] != '7.0.0':
        raise ValueError('unexpected ORCA orbital file version')
    mos = data['Molecule']['MolecularOrbitals']
    n = mol.nao
    if len(mos['MOs']) != 2*n:
        raise ValueError('expected two UHF spin blocks')
    result = []
    for offset, count in zip((0, n), mol.nelec):
        spin = dict(MOs=mos['MOs'][offset:offset+n],
                    OrbitalLabels=mos['OrbitalLabels'][offset:offset+n])
        c = orbitals(mol, dict(Molecule=dict(MolecularOrbitals=spin)))
        occ = np.array([m['Occupancy'] for m in spin['MOs']])
        if np.count_nonzero(occ == 1) != count or not np.isin(occ, (0., 1.)).all():
            raise ValueError('unexpected ORCA occupations')
        result.append(c[:, occ > 0].tolist())
    return result


def collect(directory):
    rows = {}
    for name, text in inputs():
        folder = directory/name
        out = (folder/'calc.out').read_text()
        if text != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in out:
            raise ValueError(f'unexpected ORCA run for {name}')
        if 'AO-DIIS=ON' not in out or 'NR=OFF AH=OFF' not in out:
            raise ValueError(f'unexpected solver route for {name}')
        steps = re.findall(r'^\s*(\d+)\s+(-\d+\.\d{10})\s+\S+\s+\S+\s+(\S+)'
                           r'\s+\S+\s+(\w+)\s+(\S+)', out, re.M)
        row = dict(steps=[s[3] for s in steps], initial_shift=float(steps[0][4]))
        if 'SmartSCF solve status: MAXITER' in out:
            row.update(status='MAXITER', macro=len(steps), last_gradient=float(steps[-1][2]))
        else:
            info = re.search(r'SMARTSCF CONVERGED AFTER\s+(\d+) MACROITERATIONS', out)
            if not info or 'ORCA TERMINATED NORMALLY' not in out:
                raise ValueError(f'incomplete ORCA calculation for {name}')
            row.update(status='converged', macro=int(info[1]),
                       energy=float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[1]),
                       last_gradient=float(re.search(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', out)[1]))
            if name in ('h2', 'n2'):
                row['occupied'] = occupied(reference(ROUGH[name.upper()]).mol, folder)
        rows[name] = row
    return dict(program='ORCA 7.0.0', units='Eh', inputs=dict(inputs()), rows=rows)


def curvature(mf, coeff, occupation):
    """Dense physical UHF orbital Hessian, independent of optimizer response.

    At fixed real orbitals, delta F_ai / delta X_bj has a direct term
    2(ai|bj) in every spin block and -(ab|ij)-(aj|bi) for equal spins.
    Add F_ab delta_ij - F_ji delta_ab from rotating the orbitals.
    """
    occupied = [c[:, o > 0] for c, o in zip(coeff, occupation)]
    virtual = [c[:, o == 0] for c, o in zip(coeff, occupation)]
    dm = mf.make_rdm1(coeff, occupation)
    fock = mf.get_fock(dm=dm)
    eri = mf.mol.intor('int2e', aosym='s8')

    def transform(a, b, c, d):
        matrices = (a, b, c, d)
        shape = tuple(x.shape[1] for x in matrices)
        return ao2mo.incore.general(eri, matrices, compact=False).reshape(shape)

    diag = []
    gradients = []
    for f, v, o in zip(fock, virtual, occupied):
        gradients.append((v.T @ f @ o).ravel())
        j = transform(v, o, v, o)
        response = 2*j - j.transpose(0, 3, 2, 1) - transform(v, v, o, o).transpose(0, 2, 1, 3)
        block = np.kron(v.T @ f @ v, np.eye(o.shape[1]))
        block -= np.kron(np.eye(v.shape[1]), o.T @ f @ o)
        diag.append(block + response.reshape(block.shape))
    cross = 2*transform(virtual[0], occupied[0], virtual[1], occupied[1])
    cross = cross.reshape(len(diag[0]), len(diag[1]))
    h = 2*np.block([[diag[0], cross], [cross.T, diag[1]]])
    eig, vec = np.linalg.eigh(h)
    return dict(s2=mf.spin_square(occupied)[0], pairs=len(h),
                gradient=np.linalg.norm(np.concatenate(gradients)), curvature=eig[:3].tolist(),
                **mode_check(mf, coeff, occupation, vec[:, 0]))


def mode_check(mf, coeff, occupation, vector):
    """Check an unrestricted orbital Hessian mode by finite energy rotations."""
    def energy(step):
        start = 0
        trial = []
        for c, occ in zip(coeff, occupation):
            shape = (np.count_nonzero(occ == 0), np.count_nonzero(occ > 0))
            n = shape[0]*shape[1]
            k = np.zeros((c.shape[1],)*2)
            k[np.ix_(occ == 0, occ > 0)] = vector[start:start+n].reshape(shape)
            trial.append(c @ expm(step*(k-k.T)))
            start += n
        return mf.energy_tot(dm=mf.make_rdm1(np.array(trial), occupation))

    e = mf.energy_tot(dm=mf.make_rdm1(coeff, occupation))
    plus, minus = energy(.01), energy(-.01)
    coarse = (plus+minus-2*e)/.01**2
    fine = (energy(.005)+energy(-.005)-2*e)/.005**2
    return dict(energy=e, finite=(4*fine-coarse)/3, delta_plus=plus-e, delta_minus=minus-e)


def native_orbitals(name, row):
    """Recover the ORCA occupied subspaces and complete the virtuals."""
    mf = reference({k.lower(): v for k, v in ROUGH.items()}[name.lower()])
    chol = np.linalg.cholesky(mf.get_ovlp())
    c, occ = [], []
    for block in row['occupied']:
        q = np.linalg.qr(chol.T @ block, mode='complete')[0]
        c.append(np.linalg.solve(chol.T, q))
        occ.append((np.arange(len(q)) < len(block[0])).astype(float))
    return mf, np.array(c), np.array(occ)


def native(name, row):
    mf, c, occ = native_orbitals(name, row)
    result = curvature(mf, c, occ)
    follow = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, start='ao', conv_tol_grad=1.e-7)
    return dict(molecule=name, start='ORCA', delta_orca=result['energy']-row['energy'],
                status=follow['status'], saddles=follow['saddles'],
                followed_energy=follow['e_tot'], **result)


def solution(name, start='ao', cap=.1):
    mf = reference(ROUGH[name])
    result = smartscf.kernel(mf, start=start, max_first_order=cap, conv_tol_grad=1.e-8)
    if not (result['converged'] and result['stable']):
        raise ValueError(f'failed {name}/{start}/{cap}')
    check = curvature(mf, mf.mo_coeff, mf.mo_occ)
    restart = reference(ROUGH[name])
    restart.conv_tol, restart.conv_tol_grad = 1.e-12, 1.e-8
    restart.kernel(dm0=mf.make_rdm1())
    return dict(molecule=name, start=start, bound=cap, macro=result['macro'],
                fallback=result['fallback'], gap=result['gap'],
                restart=restart.converged, delta_restart=restart.e_tot-mf.e_tot, **check)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    if opts.run:
        if not opts.orca:
            cli.error('--run requires --orca')
        run(opts.run, opts.orca.resolve())
    if opts.run or opts.collect:
        archive = collect(opts.run or opts.collect)
        opts.data.write_text(json.dumps(archive, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(opts.data.read_text())['rows']
        for system in ('h2', 'n2'):
            print(json.dumps(native(system, records[system])), flush=True)
        for system in ROUGH:
            print(json.dumps(solution(system)), flush=True)
        for start, cap in (('diis', .1), ('ao', .2)):
            print(json.dumps(solution('FeO', start, cap)), flush=True)
