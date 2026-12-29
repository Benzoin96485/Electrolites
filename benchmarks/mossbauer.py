"""57Fe shifts, nuclear operators and auxiliary-basis sensitivity with ORCA 7.

    python -m benchmarks.mossbauer
    python -m benchmarks.mossbauer --run-orca DIR
    python -m benchmarks.mossbauer --collect DIR --write orca.json
    python -m benchmarks.mossbauer --atomic --fresh fe6o4 --write fe6o4.json

Use scratch for DIR. See docs/M3_MOSSBAUER.md for the comparison levels,
spin states, SI geometries, shift calibration, and prerequisites.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.cas_xray import molecule, orbitals
from benchmarks.dkh_zora import C_ORCA
from electrolites import mossbauer as mb
from electrolites import scalar_rel as sr


DATA = Path(__file__).parent/'data/mossbauer_orca7.json'
SITES = ('fe2cl4', 'fe2cn6', 'fe2f6', 'fe3cl4', 'fe3f6', 'fe3h2o', 'fe6o4', 'feco5')
METHODS = ('nr', 'dkh2', 'x2c')
CASES = [f'{s}.{m}' for s in SITES for m in (*METHODS, 'rijcosx')] + [
    'fe6o4.rijdx', 'fe6o4.cosx_auto', 'fe6o4.rijdx_auto',
    'fe3_atom.hf', 'fe3_atom.nr', 'fe3_atom.dkh2', 'fe3_atom.x2c',
    'carbonyl.hf', 'carbonyl.dkh2', 'fluoride.hf', 'cyanide.hf',
    'fe3_atom.hf_nr_gauss', 'fe3_atom.hf_dkh2_point', 'fe3_atom.hf_dkh2_gauss',
    'fe3_atom.hf_x2c_point', 'fe3_atom.hf_x2c_gauss',
    'fe3_atom.nr_i12', 'fe3_atom.dkh2_i12', 'fe3_atom.x2c_i12',
    'fe2cl4.rotated', 'fe2f6.rotated', 'fe2cl4.stability', 'fe2cl4.rotated_stability',
    'fe2f6.stability', 'fe2f6.rotated_stability']


def run_orca(base, data):
    """Rebuild the reference directories in order, including scalar guesses."""
    root = Path(os.environ['ORCA_PATH']).resolve()
    for key in CASES:
        folder = base/key
        folder.mkdir(parents=True, exist_ok=False)
        deck = data[key]['input']
        (folder/'scf.inp').write_text(deck)
        if 'start.gbw' in deck:
            parent = base/(key.split('.')[0]+'.nr')
            shutil.copyfile(parent/'scf.gbw', folder/'start.gbw')
        for binary, name, log in [('orca', 'scf.inp', 'scf.out'),
                                  ('orca_2json', 'scf.gbw', 'conversion.log')]:
            with (folder/log).open('w') as fp:
                subprocess.run([root/binary, name], cwd=folder, stdout=fp,
                               stderr=subprocess.STDOUT, check=True)


def _matrix(text, header):
    body = text.split(header, 1)[1].splitlines()
    return [list(map(float, row.split())) for row in body[2:5]]


def extract(folder):
    """Read a converged, single-site ORCA output."""
    out = (folder/'scf.out').read_text()
    if not all(s in out for s in ('ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER')):
        raise ValueError(f'no converged output in {folder}')
    if out.count('Raw EFG matrix') != 1:
        raise ValueError('expected one Fe site')
    delta = re.search(r'Delta-EQ=.*?=\s*(\S+) MHz\s*=\s*(\S+) mm/s', out)
    row = dict(input=(folder/'scf.inp').read_text(),
               version=re.search(r'Program Version\s+(\S+)', out)[1],
               energy_Eh=float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[1]),
               rho0=float(re.search(r'RHO\(0\)=\s*(\S+)', out)[1]),
               V=_matrix(out, 'Raw EFG matrix'), dEQ_MHz=float(delta[1]),
               dEQ_mm_s=float(delta[2]))
    spin = re.search(r'Expectation value of <S\*\*2>\s*:\s*(\S+)', out)
    if spin:
        row['s2'] = float(spin[1])
    if 'Total HFC matrix' in out:
        row['A_MHz'] = _matrix(out, 'Total HFC matrix')
    if 'SCFStability' in row['input']:
        checks = out.split('WAVEFUNCTION STABILITY ANALYSIS (RHF/UHF)')[1:]
        if not checks or 'wavefunction is stable' not in checks[-1]:
            raise ValueError(f'no stable SCF solution in {folder}')
        row['stability_min'] = [float(re.findall(r'Lowest Energy\s*:\s*(\S+)', c)[-1])
                                for c in checks]
    return row


def _orbital_density(mol, info, *, fock=False):
    result = []
    matrices = []
    for k in range(2 if mol.spin else 1):
        sl = slice(k*mol.nao, (k+1)*mol.nao)
        o = {key: info[key][sl] for key in ('MOs', 'OrbitalLabels')}
        c = orbitals(mol, {'Molecule': {'MolecularOrbitals': o}})
        occ = np.array([q['Occupancy'] for q in o['MOs']])
        result.append((c*occ) @ c.T)
        if fock:
            sc = mol.intor_symmetric('int1e_ovlp') @ c
            matrices.append((sc*np.array([q['OrbitalEnergy'] for q in o['MOs']])) @ sc.T)
    return np.array(result) if mol.spin else result[0], np.array(matrices)


def _model(mol, deck, *, match_c=False):
    if 'B3LYP' in deck:
        mf = dft.KS(mol, xc='B3LYP5')
        mf.grids.level = 5
    else:
        mf = scf.HF(mol)
    if 'FiniteNuc true' in deck:
        for k in range(mol.natm):
            mol.set_nuc_mod(k, gto.mole.dyall_nuc_mod(mol.atom_charge(k)))
    for key in ('dkh2', 'x2c'):
        if key.upper() in deck:
            mf = sr.scalar_relativistic(mf, method=key, light_speed=C_ORCA if match_c else None)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-11, 1.e-7, 70
    return mf


def _operators(mf, dm, hfc):
    # Use the ground-state g from the conventional 57Fe HFC table here.
    # The electronic field is independent of this factor.
    spin = (0., 0., .5*mf.mol.spin) if hfc else None
    p = mb.analyze(mf, dm=dm, isotope=mb.Fe57(mu_ground=.1809/2), spin=spin)[0]
    row = dict(rho0=p['rho0'], V=p['V'].tolist(), dEQ_mm_s=p['dEQ_mm_s'])
    if getattr(mf, 'with_x2c', None) is not None:
        row['bare_rho0'] = sr.contact_density(mf, dm=dm, atoms=[0], picture_change=False)[0]
    if hfc:
        row.update(A_MHz=p['hfc']['A'].tolist(), field_t=p['field_t'].tolist())
    return row


def _read(folder, row):
    info = json.loads((folder/'scf.json').read_text())['Molecule']
    basis = {}
    for atom in info['Atoms']:
        basis[atom['ElementLabel']] = [
            ['spdf'.index(b['Shell']), *map(list, zip(b['Exponents'], b['Coefficients']))]
            for b in atom['Basis']]
    mol = molecule(row['input'], basis)
    atom_hf = folder.name.startswith('fe3_atom.hf')
    dm, fock = _orbital_density(mol, info['MolecularOrbitals'], fock=atom_hf)
    return mol, dm, fock


def collect(folder):
    """Compare the nuclear operators on exactly the same orbitals and basis."""
    row = extract(folder)
    mol, dm, fock = _read(folder, row)
    mf = _model(mol, row['input'], match_c=True)
    row['shared'] = _operators(mf, dm, 'A_MHz' in row)
    if fock.size:
        # ORCA 7 manual 9.3. 1elIntegralsRel requests X2C, including for
        # a DKH2 gbw. Recover the actual HF core from each canonical Fock.
        inferred = fock-mf.get_veff(dm=dm)
        row['shared'].update(h00_Eh=mf.get_hcore()[0, 0],
                             hcore_error_Eh=abs(inferred-mf.get_hcore()).max())
    return row


def _path(s, d0, d1):
    """Occupied-space principal angles and an idempotent density path per spin."""
    chol = np.linalg.cholesky(s).T

    def occupied(d):
        val, vec = np.linalg.eigh(chol @ d @ chol.T)
        return np.linalg.solve(chol, vec[:, val > .5])

    factors = []
    for a, b in zip(d0, d1):
        ca, cb = occupied(a), occupied(b)
        u, sigma, vt = np.linalg.svd(ca.T @ s @ cb)
        angle = np.arccos(np.clip(sigma, 0., 1.))
        factors.append((ca @ u, cb @ vt.T, angle/np.pi))

    def trial(t):
        result = []
        for x, y, theta in factors:
            c = ((1-t)*np.sinc((1-t)*theta)*x+t*np.sinc(t*theta)*y)/np.sinc(theta)
            result.append(c @ c.T)
        return np.array(result)

    return [np.cos(a[-1]*np.pi) for _, _, a in factors], trial


def _refine_root(mol, dm):
    mf = mb.configure_grid(dft.UKS(mol, xc='B3LYP5'))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-11, 1.e-6, 90
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('internal stability requires converged orbitals')
    return mf


def _root_properties(mf):
    p = mb.analyze(mf)[0]
    return dict(energy_Eh=mf.e_tot, rho0=p['rho0'], dEQ_mm_s=p['dEQ_mm_s'], V=p['V'].tolist())


def _stability(mol, dms):
    """Check both common-frame chloride roots and leave the first along a descent direction."""
    from pyscf.scf import stability
    from electrolites import trah

    first, second = [_refine_root(mol, dm) for dm in dms]
    status = []
    for mf in (first, second):
        _, stable = stability.uhf_internal(mf, with_symmetry=False, return_status=True,
                                           verbose=4, nroots=2, tol=1.e-6)
        status.append(bool(stable))
    result = trah.kernel(first, mo_coeff=first.mo_coeff, mo_occ=first.mo_occ,
                         conv_tol=1.e-10, max_macro=50, max_micro=100)
    if not result['converged'] or not result['stable']:
        raise RuntimeError('TRAH did not find an internally stable solution')
    out = {k: result[k] for k in ('macro', 'products', 'saddles', 'eigenvalues', 'stable',
                                   'gradient_norm')}
    out.update(_root_properties(first))
    return status, out


def branches(base, name, data):
    """Rotate both guesses to one geometry and diagnose different SCF solutions."""
    key, alt = f'{name}.nr', f'{name}.rotated'
    mol, d0, _ = _read(base/key, data[key])
    rotated, d1, _ = _read(base/alt, data[alt])
    r = np.array([[-2., -2., 1.], [-2., 1., -2.], [1., -2., -2.]])/3
    np.testing.assert_allclose(rotated.atom_coords(), mol.atom_coords() @ r.T, atol=1.e-11)
    u = mol.ao_rotation_matrix(r)
    s = mol.intor_symmetric('int1e_ovlp')
    np.testing.assert_allclose(u.T @ rotated.intor_symmetric('int1e_ovlp') @ u, s, atol=1.e-11)
    back = u.T @ d1 @ u
    sigma, _ = _path(s, d0, back)
    p = mb.analyze(scf.UHF(mol), dm=back)[0]
    err = abs(p['V']-r.T @ np.array(data[alt]['V']) @ r).max()
    optimized, records = [], []
    for dm in (d0, back):
        mf = mb.configure_grid(dft.UKS(mol, xc='B3LYP5'))
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-10, 1.e-6, 110
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError('rotated density reoptimization failed')
        optimized.append(mf.make_rdm1())
        records.append(_root_properties(mf))
    final_sigma, path = _path(s, *optimized)
    energies = []
    for t in (-.05, 0., .05, .5, .95, 1., 1.05):
        dm = path(t)
        q = mb.analyze(mf, dm=dm)[0]
        energies.append([t, mf.energy_tot(dm=dm), q['dEQ_mm_s']])
    data[alt]['common_frame'] = dict(efg_error=err, sigma_min=sigma, optimized=records,
                                     final_sigma_min=final_sigma, path=energies)
    if name == 'fe2cl4':
        # The two signs of the unstable displacement can lead to distinct
        # minima. Check which one the automatic ORCA restart reached.
        stab = f'{name}.stability'
        source, dm, _ = _read(base/stab, data[stab])
        mf = _refine_root(source, dm)
        restarted = _root_properties(mf)
        restarted['sigma_min'] = [_path(s, d, mf.make_rdm1())[0] for d in optimized]
        status, minimum = _stability(mol, optimized)
        data[alt]['common_frame'].update(internal_stability=status, trah=minimum,
                                         restarted=restarted)


def atomic(data):
    """Independent UHF/UKS, including a quadrature study on a 6S Fe(III) ion."""
    for key, row in data.items():
        if not key.startswith('fe3_atom.') or key.endswith('_i12'):
            continue
        deck = row['input']
        mol = molecule(deck, mb.romelt_basis())
        for level in (None,) if 'UHF' in deck else (3, 5, 'dense'):
            mf = _model(mol.copy(), deck, match_c=True)
            if level == 'dense':
                mb.configure_grid(mf)
            elif level is not None:
                mf.grids.level = level
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f'failed atomic SCF {key} at level {level}')
            p = _operators(mf, mf.make_rdm1(), 'A_MHz' in row)
            p['energy_Eh'] = mf.e_tot
            if level in (None, 'dense'):
                row['fresh'] = p
            else:
                row[f'level{level}_rho0'] = p['rho0']


def _guess(deck, mol, project):
    """Initial B3LYP5 density from coarse-grid SCF, optionally via def2-SVP."""
    def cheap(x):
        f = dft.KS(x, xc='B3LYP5')
        f.grids.level, f.conv_tol, f.max_cycle = 1, 1.e-6, 40
        return f

    low = cheap(mol)
    dm = None
    if project:
        small = cheap(molecule(deck, 'def2-svp'))
        small.damp, small.diis_start_cycle, small.level_shift = .5, 5, .25
        small.max_cycle = 32
        small.kernel()
        dm = scf.addons.project_dm_nr2nr(small.mol, small.make_rdm1(), mol)
        low.damp, low.diis_start_cycle, low.level_shift = .55, 5, .3
        low.max_cycle = 36
    low.kernel(dm0=dm)
    return low.make_rdm1()


def fresh(site, data):
    """Independent all-electron B3LYP5 SCFs. No ORCA orbitals or basis import."""
    deck = data[f'{site}.nr']['input']
    mol = molecule(deck, mb.romelt_basis())
    project = site in ('fe2cl4', 'fe2cn6', 'fe2f6', 'fe3cl4', 'feco5')
    dm = _guess(deck, mol, project)
    result = {}
    for method in METHODS:
        key = f'{site}.{method}'
        mf = _model(mol.copy(), data[key]['input'])
        if site in ('fe2cl4', 'fe2f6'):
            mf.conv_tol_grad, mf.max_cycle = 1.e-6, 120
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError(f'failed fresh SCF for {key}')
        dm = mf.make_rdm1()
        result[key] = refine(mol, data[key]['input'], dm, mf.e_tot)
    return result


def refine(mol, deck, dm, energy):
    """Reoptimize on a denser Fe grid from the independent level-5 SCF."""
    mf = mb.configure_grid(_model(mol.copy(), deck))
    coarse = mb.analyze(mf, dm=dm)[0]
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-10, 1.e-6, 90
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('failed dense-grid SCF')
    p = mb.analyze(mf, geometry='TPSS')[0]
    return dict(energy_Eh=mf.e_tot, rho0=p['rho0'], V=p['V'].tolist(),
                dEQ_mm_s=p['dEQ_mm_s'], protocol=vars(p['protocol']),
                level5=dict(energy_Eh=energy, rho0=coarse['rho0'],
                            V=coarse['V'].tolist(), dEQ_mm_s=coarse['dEQ_mm_s']))


def validation_fit(data, method):
    """Eight-point calibration experiment on independent SCFs, for diagnostics only."""
    tab = mb.romelt().regression
    measured = dict(zip(tab.names, tab.shift))
    rows = [data[f'{s}.{method}']['fresh'] for s in SITES]
    protocols = {mb.Protocol(**r['protocol']) for r in rows}
    if len(protocols) != 1:
        raise ValueError('inconsistent calibration protocols')
    return mb.fit([r['rho0'] for r in rows], [measured[s] for s in SITES],
                  protocol=protocols.pop(), names=SITES,
                  reference='Römelt et al. SI S41, experimental column',
                  source='Eight-molecule illustration, PySCF B3LYP5 level 5 with Fe (360, 590)')


def report(data):
    print('Same orbitals, largest absolute errors')
    for key in ('rho0', 'V', 'A_MHz'):
        error, case = max((abs(np.asarray(r[key])-r['shared'][key]).max(), k)
                          for k, r in data.items() if key in r)
        print(f'  {key:<12} {error:.6g} ({case})')
    f = mb.romelt()
    print('Diagnostic transfer of the aqueous S41 relation to vacuum densities')
    print('Fe site    direct rho0     def2/J rho0     direct shift    shift difference')
    for name in SITES:
        direct, fitted = (data[f'{name}.{s}']['rho0'] for s in ('nr', 'rijcosx'))
        shift = f.predict(direct, extrapolate='allow')
        print(f'{name:9} {direct:14.7f}  {fitted:14.7f} {shift:15.6f} '
              f'{f.alpha*(fitted-direct):15.6f}')
    for method in METHODS:
        rows = [data[f'{s}.{method}'] for s in SITES]
        if not all('fresh' in r for r in rows):
            continue
        fit = validation_fit(data, method)
        dr = max(abs(r['rho0']-r['fresh']['rho0']) for r in rows)
        print(f'{method} max density error {dr:.6g}, validation slope {fit.alpha:.6f}, '
              f'LOO RMSE {fit.regression.loo_rmse:.5f} mm/s')
        if method == 'nr':
            si = dict(zip(f.regression.names, f.regression.density))
            dr = max(abs(si[s]-r['fresh']['rho0']) for s, r in zip(SITES, rows))
            print(f'Maximum change from S41 {dr:.6g} bohr^-3, {abs(f.alpha)*dr:.5f} mm/s')
    for name in ('fe2cl4', 'fe2f6'):
        a, b, c = (data[f'{name}.{s}'] for s in ('nr', 'rotated', 'stability'))
        print(f"{name} ORCA dEQ (mm/s) original {a['dEQ_mm_s']:+.6f}, "
              f"rotated {b['dEQ_mm_s']:+.6f}, stability {c['dEQ_mm_s']:+.6f}")
        if 'trah' in b.get('common_frame', {}):
            q = b['common_frame']
            print(f"Common frame internal stability {q['internal_stability']}, "
                  f"TRAH dEQ {q['trah']['dEQ_mm_s']:+.6f} mm/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run-orca', type=Path)
    mode.add_argument('--collect', type=Path)
    parser.add_argument('--fresh', nargs='+', choices=SITES)
    parser.add_argument('--atomic', action='store_true')
    parser.add_argument('--branches', type=Path, help='ORCA directories with scf.json')
    parser.add_argument('--write', type=Path)
    args = parser.parse_args()
    if args.collect:
        data = {key: collect(args.collect/key) for key in CASES}
    else:
        data = json.loads(DATA.read_text())
    if args.run_orca:
        return run_orca(args.run_orca, data)
    if args.atomic:
        atomic(data)
    if args.branches:
        for name in ('fe2cl4', 'fe2f6'):
            branches(args.branches, name, data)
    if args.fresh:
        for name in args.fresh:
            for key, result in fresh(name, data).items():
                data[key]['fresh'] = result
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    report(data)


if __name__ == '__main__':
    main()
