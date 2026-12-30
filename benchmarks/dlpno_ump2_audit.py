"""Independent D05 checks of UHF-DLPNO-MP2 screening and UKS gradients.

python -m benchmarks.dlpno_ump2_audit --inputs /path/to/scratch
python -m benchmarks.dlpno_ump2_audit --verify /path/to/scratch
python -m benchmarks.dlpno_ump2_audit --screen --energies [--gpu]
python -m benchmarks.dlpno_ump2_audit --slopes [--gpu] [--gpu-scf]
python -m benchmarks.dlpno_ump2_audit --pair-slopes [--gpu]
python -m benchmarks.dlpno_ump2_audit --local /path/to/scratch [--gpu]
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.dlpno_ump2 import DATA, read_orca, setup
from electrolites.dhdft import PARAMETERS
from electrolites.dlpno_ump2 import (DLPNO_UMP2, dipole_bound, dipole_energy, dipole_vectors,
                                    su, tighten)

SCREEN = DATA.with_name('dlpno_ump2_screen_orca7.json')
LOCAL = DATA.with_name('dlpno_ump2_local_orca7.json')
# TCutC is a coefficient cutoff in ORCA. We do not screen LMO coefficients.
SWITCH = {'TCutDO': 'T_CUT_DO', 'TCutMKN': 'T_CUT_MKN', 'TCutPNO': 'T_CUT_PNO',
          'FCut': 'F_CUT'}
CASES = ('ch3oo', 'ch3oo-b2plyp', 'water2', 'pbenzyne-bs')
LEVELS = ('NormalPNO', 'TightPNO')
SPINS = ('aa', 'bb', 'ab')
NH2 = np.array([[0., 0., 0.], [0., .8, .62], [.05, -.82, .6]])
TIGHT = dict(R_CONVERGENCE=1e-10, E_CONVERGENCE=1e-12)


def water(distance, level='NormalPNO'):
    """Two parallel water molecules, oxygen displacement (0, .1, distance) Å."""
    header = json.loads(DATA.read_text())['water2']['input'].split('* xyz')[0]
    header = header.replace('RI-MP2', 'DLPNO-MP2 NormalPNO')
    if level.startswith('cut-'):
        header += '%mp2 TCutPre '+level[4:]+' end\n'
    return header + (f'* xyz 0 1\nO 0 0 0\nH 0 .76 .59\nH 0 -.76 .59\n'
                     f'O 0 .1 {distance}\nH 0 .86 {distance+.59}\nH 0 -.66 {distance+.59}\n*\n')


def decks():
    original = json.loads(DATA.read_text())
    for name in CASES:
        for level in LEVELS:
            text = original[name]['input'].replace('RI-MP2', f'DLPNO-MP2 {level}')
            text = text.replace('RI-B2PLYP', f'DLPNO-B2PLYP {level}')
            yield name+'/'+level, text, original[name]['levels'][level]
    for key, row in json.loads(SCREEN.read_text()).items():
        name, level = key.split('/')
        yield key, water(int(name[3:]), level), row
    text = original['pbenzyne-bs']['input'].replace('RI-MP2', 'DLPNO-MP2 NormalPNO')
    for name, row in json.loads(LOCAL.read_text()).items():
        keywords = row['keywords']
        deck = text.replace('* xyz', '%mp2 '+keywords+' end\n* xyz')
        yield 'pbenzyne-bs/'+name, deck, {'corr': row['corr']}


def inputs(root):
    for key, text, _ in decks():
        path = root / key / 'case.inp'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def verify(root):
    for key, deck, old in decks():
        path = root / key / 'case.out'
        if path.with_suffix('.inp').read_text().strip() != deck.strip():
            raise ValueError(f'wrong input for {key}')
        row = read_orca(path)
        if 'skipped' in old:
            matches = re.findall(r'(\d+) OF +\d+ (AA|BB|AB) PAIRS WERE SKIPPED', path.read_text())
            if [s.lower() for n, s in matches] != list(SPINS):
                raise ValueError(f'missing spin sectors in {key}')
            row['skipped'] = [int(n) for n, s in matches]
        diff = {k: np.max(abs(np.asarray(v)-row[k])) for k, v in old.items()}
        print(key, ' '.join(f'{k} {v:.2e}' for k, v in diff.items()))
        if max(diff.values()) > 1e-8:
            raise ValueError(f'ORCA 7.0.0 verification failed for {key}')


def screen_case(mf, options, key, backend):
    level = key.split('/')[1]
    cut = float(level[4:]) if level.startswith('cut-') else 1.e-6
    mp = DLPNO_UMP2(mf, FIT_POPULATION='mulliken', backend=backend, T_CUT_PRE=cut, **options)
    mp.kernel()
    rows = [mp.spin_components[k] for k in SPINS]
    old = json.loads(SCREEN.read_text())[key]
    skipped = [r['distant'] for r in rows]
    err = max(abs(r['dipole']-x) for r, x in zip(rows, old['dipole']))
    print(key, 'skipped', skipped, f'dipole error {err:.3g} corr error {mp.e_corr-old["corr"]:.3g}',
          flush=True)
    if skipped != old['skipped'] or err > 1.e-10 or abs(mp.e_corr-old['corr']) > 3.e-8:
        raise ValueError(f'inconsistent screening for {key}')
    return mp


def screening_predictions(mp, cut):
    """AA predictions on the 16 interfragment pairs at 9 Å.

    Return the numbers skipped by dot-product and collinear estimates
    with spatial multiplicities 1 and 4. All pairs pass the DOI test.
    """
    sel, o = mp.selection, mp.orb[0]
    r = mp.mol.intor_symmetric('int1e_r', comp=3)
    centers = np.einsum('mi,xmn,ni->ix', o.l, r, o.l)
    bounds = []
    for s, t, i, j in sel.distant:
        if (s, t) != (0, 0):
            continue
        args = []
        for k in (i, j):
            args.extend(dipole_vectors(o.l[:, k], o.p, r, o.s_pao, o.f_pao, sel.dipole[0][k],
                                       mp.opt['S_CUT'], np.einsum, su.orthocanonicalize))
            args.append(o.f_lmo[k, k])
        rij = centers[i]-centers[j]
        _, dot, den = dipole_energy(*args, rij)
        old = 4.*(dot**2/den).sum()/(rij @ rij)**3
        new = dipole_bound(*args, rij)/4.
        bounds.append((old, new, 4*old, 4*new))
    if len(bounds) != 16:
        raise ValueError('predictions need all 16 distant AA pairs at 9 Å')
    return (np.array(bounds) < cut).sum(axis=0)


def screen(backend):
    for distance in (6, 9, 14):
        mf, options = setup(water(distance))
        mp = screen_case(mf, options, f'far{distance}/NormalPNO', backend)
        if distance == 9:
            for key in json.loads(SCREEN.read_text()):
                if '/cut-' in key:
                    print('AA predictions', screening_predictions(mp, float(key.split('cut-')[1])))
                    screen_case(mf, options, key, backend)


def energies(backend):
    original = json.loads(DATA.read_text())
    for name in CASES:
        mf, options = setup(original[name]['input'])
        for level in LEVELS:
            old = original[name]['levels'][level]
            for mode in ('restricted', 'mulliken'):
                mp = DLPNO_UMP2(mf, level, FIT_POPULATION=mode, backend=backend, **options)
                mp.kernel()
                print(name, level, mode, f'corr {mp.e_corr-old["corr"]:+.4e}', end=' ')
                for i, spin in enumerate(SPINS):
                    row = mp.spin_components[spin]
                    actual = sum(old[k][i] for k in ('pairs', 'pno_trunc', 'dipole'))
                    print(f'{spin} {row["scaled"]-actual:+.4e}', end=' ')
                print(flush=True)


def align_occupied(mp, molden_path):
    """Project the exported orbitals onto the *same* PySCF occupied spans.

    ORCA and PySCF can converge to spin-flipped broken-symmetry solutions.
    Require agreement of the two occupied subspaces, trying both labelings.
    """
    from pyscf.tools import molden
    from scipy.optimize import linear_sum_assignment
    from electrolites.dlpno.reference_cpu import stationary_boys, boys_curvature
    mol, _, coeff, *_ = molden.load(str(molden_path), verbose=0)
    if (not np.array_equal(mol.atom_charges(), mp.mol.atom_charges()) or
            np.max(abs(mol.atom_coords()-mp.mol.atom_coords())) > 1e-6 or
            np.shape(coeff) != (2, mp.mol.nao, mp.mol.nao)):
        raise ValueError('wrong geometry or orbital count in the Molden file')
    left = [o.l for o in mp.orb]
    r = mp.mol.intor_symmetric('int1e_r', comp=3)
    for order in ((0, 1), (1, 0)):
        aligned = []
        for spin, c in enumerate(left):
            d = coeff[order[spin]][:, mp.ncore:mp.nocc[spin]]
            m = c.T @ mp.s @ d
            u, w, v = np.linalg.svd(m)
            if np.max(abs(w-1.)) > 1.e-6:
                break
            aligned.append(c @ (u @ v))
            match = linear_sum_assignment(-abs(m))
            print('ab'[spin], 'min singular', w.min(), 'min matched', abs(m)[match].min())
        if len(aligned) == 2:
            break
    else:
        raise ValueError('exported orbitals do not span the same correlated occupied spaces')
    print('ORCA spin order', order)
    for key, orbitals in (('native', left), ('ORCA projected', aligned)):
        for spin, c in zip('ab', orbitals):
            # Check the original point and polish only for the local
            # curvature test. Return the projection unchanged for energies.
            info, _ = boys_curvature(mp.mol, c)
            p = stationary_boys(mp.mol, c)
            final, _ = boys_curvature(mp.mol, p)
            score = np.sum(np.einsum('mi,xmn,ni->ix', p, r, p)**2)
            print(key, spin, 'g0', info['stationary_residual'], 'max polish', abs(c-p).max(),
                  'sum |r_i|^2', score, 'g', final['stationary_residual'],
                  'scaled curvature', final['scaled_curvature'], flush=True)
    return aligned


def localization(root, backend):
    """Test one change of occupied rotation at fixed SCF, spin and thresholds.

    In pbenzyne-bs/NormalPNO copy case.loc to local.gbw and export it
    with orca_2mkl local -molden before running this test.
    """
    case = json.loads(DATA.read_text())['pbenzyne-bs']
    mf, opts = setup(case['input'])
    opts.update(FIT_POPULATION='mulliken', backend=backend)
    mp = DLPNO_UMP2(mf, **opts)
    mp._orbitals()
    aligned = align_occupied(mp, root/'pbenzyne-bs'/'NormalPNO'/'local.molden.input')
    rows = {level: case['levels'][level] for level in LEVELS}
    rows.update(json.loads(LOCAL.read_text()))
    for name, row in rows.items():
        level = name if name in LEVELS else 'NormalPNO'
        off = {SWITCH[k]: 0. for k in row.get('keywords', '').split()[::2] if k in SWITCH}
        for key, coeff in (('native', [o.l for o in mp.orb]), ('projected', aligned)):
            work = DLPNO_UMP2(mf, level, c_lmo=coeff, **off, **opts)
            work.kernel()
            sel = work.selection
            nr = [np.mean([sel.ranks[p][0] for p, pair in enumerate(sel.pairs)
                           if pair[:2] == spin]) for spin in ((0, 0), (1, 1), (0, 1))]
            err = work.e_corr-row['corr']
            print(name, key, f'corr {work.e_corr:.12f} error {err:+.4g} PNO',
                  np.round(nr, 3), flush=True)
            if key == 'projected' and abs(err) > 3.e-7:
                raise ValueError(f'large residual for the aligned calculation {name}')


def reference(mol, xc, dm=None, level=0, gpu_scf=False):
    mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
    if gpu_scf:
        mf = mf.to_gpu()
    if xc:
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    if gpu_scf:
        mf.set(conv_tol=1e-11, conv_tol_grad=2e-9, max_cycle=80, direct_scf_tol=1e-15)
    else:
        mf.set(conv_tol=1e-10, conv_tol_grad=1e-6, max_cycle=120)
    mf.kernel(dm)
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {xc}')
    return mf if gpu_scf else tighten(mf)


def directional(mp, xyz, direction, solver, step=2.e-3):
    """Two central derivatives of displaced total energies at fixed selection."""
    def value(h):
        return mp.copy_for(solver(xyz+h*direction)).kernel()
    a, b = [(value(h)-value(-h))/(2*h) for h in (step, step/2)]
    return np.array([a, b, (4*b-a)/3])


def pair_slopes(backend):
    """Two NH2 fragments, with unequal spin occupations or a spin-flipped guess."""
    atoms = np.vstack((NH2, [[.1, .2, 6.], [.7, .75, 6.4], [-.5, -.6, 6.55]]))
    mol = gto.M(atom=list(zip('NHHNHH', atoms)), spin=2, basis='6-31g', verbose=0)
    x = mol.atom_coords()
    u = np.random.default_rng(1).normal(size=x.shape)
    high = reference(mol, None)
    guess = np.asarray(high.make_rdm1()).copy()
    half = mol.aoslice_by_atom()[3, 2]
    guess[:, half:, half:] = guess[::-1, half:, half:].copy()
    for kind in ('broken', 'triplet', 'fitted-all-electron'):
        def solver(y, dm):
            m = mol.set_geom_(y, unit='B', inplace=False)
            if kind == 'broken':
                m.spin = 0
            mf = scf.UHF(m)
            if kind == 'fitted-all-electron':
                mf = mf.density_fit()
            mf.set(conv_tol=1e-9, conv_tol_grad=1e-5, max_cycle=200).kernel(dm)
            if not mf.converged:
                raise RuntimeError(f'failed SCF in {kind}')
            return tighten(mf)

        mf = solver(x, guess if kind == 'broken' else None)
        opts = dict(auxbasis='def2-svp-ri', **TIGHT)
        if kind == 'fitted-all-electron':
            opts.update(frozen_core=False, c_os=1.2, c_ss=1./3)
        mp = DLPNO_UMP2(mf, backend=backend, **opts)
        mp.kernel()
        g = mp.nuc_grad_method().kernel()
        dm = mf.make_rdm1()
        fd = directional(mp, x, u, lambda y: solver(y, dm))
        err = (g*u).sum()-fd
        print(kind, 'S2', mf.spin_square()[0], 'distant', len(mp.selection.distant),
              'energy', mp.e_corr, 'slope', (g*u).sum(), 'errors', err,
              'translation', abs(g.sum(axis=0)).max(), mp.gpu_stats, flush=True)
        if abs(err[-1]) > 5e-8 or abs(g.sum(axis=0)).max() > 1e-8:
            raise ValueError(f'gradient discrepancy for {kind}')
        if kind == 'broken' and (mf.spin_square()[0] < .9 or not mp.selection.distant):
            raise ValueError('expected a broken-symmetry solution with distant pairs')


def slopes(backend, gpu_scf=False):
    mol = gto.M(atom=list(zip('NHH', NH2)), spin=1, basis='6-31g', verbose=0)
    xyz = mol.atom_coords()
    u = np.random.default_rng(22).normal(size=xyz.shape)
    codes = [None, 'b3lyp', 'tpss'] if gpu_scf else [None, 'lda,vwn', PARAMETERS['B2PLYP'][0],
                                                      'tpss', 'camb3lyp']
    for xc in codes:
        def solver(x, dm=None):
            a = mol.set_geom_(x, unit='B', inplace=False)
            return reference(a, xc, dm, int(gpu_scf), gpu_scf)
        mf = solver(xyz)
        dm = mf.make_rdm1()
        # Deliberately unequal weights test the OS and SS adjoints even
        # when the *reference* XC was chosen from a double hybrid.
        opt = dict(c_os=1.2, c_ss=.33, auxbasis='def2-svp-ri', **TIGHT)
        mp = DLPNO_UMP2(mf, backend=backend, **opt)
        mp.kernel()
        g = mp.nuc_grad_method().kernel()
        frozen = mp.nuc_grad_method(grid_response=False).kernel()
        fd = directional(mp, xyz, u, lambda x: solver(x, dm))
        print(xc, 'moving minus differences', (g*u).sum()-fd,
              'fixed minus extrapolated', (frozen*u).sum()-fd[-1],
              'translation', abs(g.sum(axis=0)).max(), mp.gpu_stats, flush=True)
        if abs((g*u).sum()-fd[-1]) > (5e-7 if gpu_scf else 2e-8):
            raise ValueError(f'gradient discrepancy for {xc}')
        if backend == 'gpu':
            other = DLPNO_UMP2(mf, **opt)
            other.kernel()
            print('GPU/CPU E, g, D', abs(mp.e_corr-other.e_corr),
                  abs(g-other.nuc_grad_method().kernel()).max(),
                  abs(mp.make_rdm1()-other.make_rdm1()).max(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--local', type=Path)
    for flag in ('screen', 'energies', 'slopes', 'pair-slopes', 'gpu', 'gpu-scf'):
        parser.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    device = 'gpu' if args.gpu else 'cpu'
    if args.inputs:
        inputs(args.inputs)
    if args.verify:
        verify(args.verify)
    if args.local:
        localization(args.local, device)
    if args.screen:
        screen(device)
    if args.energies:
        energies(device)
    if args.slopes:
        slopes(device, args.gpu_scf)
    if args.pair_slopes:
        pair_slopes(device)
