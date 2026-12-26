"""Independent CH branch and CEPA controls for csf_ropt2_gradient."""
import json

import numpy as np
from pyscf import fci, gto, mcscf
from scipy.linalg.lapack import dsytrf

from benchmarks import csf_cepa0
from benchmarks.csf_ropt2 import reference
from electrolites import csf_rohf, csf_ropt2
from electrolites._csf_numgrad import _overlap


GROUPS = ('chtransverse', 'chrot', 'chsign')


def phase_seeds(root):
    """Make eight GBW input JSON files differing by open-orbital phases."""
    source = (root/'chtransverse'/'cepa50yp'/'calc.json').read_text()
    for k in range(8):
        bits = f'{k:03b}'
        info = json.loads(source)
        mol = info['Molecule']
        mol['BaseName'] = 'phase'
        for atom in mol['Atoms']:
            atom.pop('BasisAuxC', None)
        for mo, flag in zip(mol['MolecularOrbitals']['MOs'][2:5], bits):
            if flag == '1':
                mo['MOCoefficients'] = [-x for x in mo['MOCoefficients']]
        (root/'chsign'/('sign'+bits)/'phase.json').write_text(json.dumps(info))


def doublet_block(mf, ref):
    """Direct nine-determinant H and the seven complementary doublets."""
    if ref['csf'] != '++-':
        raise ValueError('expected ++-')
    c = ref['mo_coeff']
    cas = mcscf.CASCI(mf, 3, (2, 1))
    addr, mat = fci.direct_spin1.pspace(cas.get_h1eff(c)[0], cas.get_h2eff(c),
                                       3, (2, 1), np=9)
    h = np.empty((9, 9))
    h[np.ix_(addr, addr)] = mat
    u = csf_rohf.ci_vector('++-').ravel()
    q = [csf_rohf.ci_vector('+-+').ravel()]
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            # Pair i and single j. Convert orbital-major alpha,beta to
            # alpha-string first. The beta crosses one alpha iff i < j.
            a = fci.cistring.str2addr(3, 2, (1 << i) | (1 << j))
            q.append((-1)**(i < j)*np.eye(9)[a*3+i])
    q = np.column_stack(q)
    a = q.T @ h @ q - (u @ h @ u)*np.eye(7)
    v = q.T @ h @ u
    return a, v


def contractions(a, v):
    """Physical inverse and a diagnostic using literal lower factor storage."""
    fac, pivots, info = dsytrf(a, lower=1)
    if info:
        raise ValueError(f'DSYTRF info={info}')
    storage = np.tril(fac)+np.tril(fac, -1).T
    return -v @ np.linalg.solve(a, v), -v @ storage @ v, pivots


def point(archive, name):
    """Check a transverse point at fixed ORCA orbitals."""
    mf, ref, _ = reference(archive, name)
    row = archive['cases'][name]
    a, v = doublet_block(mf, ref)
    linear, storage, pivots = contractions(a, v)
    out = csf_ropt2.kernel(mf, ref, internal='cepa0')
    errors = [abs(value-row['e_class'][key]) for key, value in out['e_class'].items()]
    if max(errors) > 1.e-9 or abs(linear-out['e_internal']) > 1.e-10:
        raise AssertionError(name)
    if 'DoCEPA true' in row['deck']:
        if abs(storage-row['e_internal']) > 1.e-10:
            raise AssertionError(name)
    elif not row['fallback']:
        raise AssertionError('expected a CISD fallback')
    # The seven-dimensional complement plus the original CSF is the
    # entire doublet block. Projected eigenvectors give reference weights.
    h = np.block([[np.zeros((1, 1)), v[None, :]], [v[:, None], a]])
    e, c = np.linalg.eigh(h)
    if row['fallback'] and abs(e[0]-row['e_internal']) > 1.e-9:
        raise AssertionError('unexpected CISD root')
    return dict(mf=mf, occupied=ref['mo_coeff'][:, :5], linear=linear,
                storage=storage, pivots=pivots, weight=max(c[0]**2),
                scf=out['e_ref'], internal=row['e_internal'], total=row['e_tot'])


def transverse(runs, kind, units, axis):
    """Compare each displaced CSF to the center, then +h to rotated -h."""
    archive = runs['chtransverse']
    label = f'{kind}{units}{axis}'
    seed = ('gradientcepa', 'ch') if kind == 'cepa' else ('gradientfine', 'ch_exact')
    mf, ref, _ = reference(runs[seed[0]], seed[1])
    u = csf_rohf.ci_vector('++-')
    points = [point(archive, label+t) for t in 'pm']
    for p in points:
        cross = gto.intor_cross('int1e_ovlp', mf.mol, p['mf'].mol)
        m = ref['mo_coeff'][:, :5].T @ cross @ p['occupied']
        p['overlap'] = abs(_overlap(m, 2, (2, 1), u, u))
        p['shell'] = np.linalg.svd(m[2:4, 2:4], compute_uv=False)[-1]
    plus, minus = points
    rot = gto.mole.ao_rotation_matrix(mf.mol, np.diag([-1., -1., 1.]))
    m = minus['occupied'].T @ minus['mf'].get_ovlp() @ rot @ plus['occupied']
    rotated = abs(_overlap(m, 2, (2, 1), u, u))
    derivative = (plus['total']-minus['total'])/(2.e-4*units)
    return points, rotated, derivative


def controls(runs):
    print('CH transverse      ORCA pair    center overlap    rotated    max weight')
    for kind, units in [('cepa', 25), ('cepa', 50), ('cepa', 100), ('cisd', 50)]:
        for axis in 'xy':
            points, rot, derivative = transverse(runs, kind, units, axis)
            ov = max(p['overlap'] for p in points)
            weight = max(p['weight'] for p in points)
            print(f'{kind}{units}{axis:4} {derivative:16.9f} {ov:15.7f} {rot:11.7f} {weight:12.6f}')
            if ov > .5 or rot < .995 or weight > .6:
                raise AssertionError('expected a common alternative CH reference')
    for units in (38, 67):
        archive = runs['chrot']
        points = [point(archive, f'r{units}t{n}') for n in range(8)]
        error = max(abs(p['internal']-p['storage']) for p in points)
        spreads = [np.ptp([p[key] for p in points]) for key in ('scf', 'linear', 'internal')]
        print(f'CH radius {units*1.e-4:.4f} bohr, SCF/linear/DoCEPA ranges in Eh',
              *(f'{x:.3g}' for x in spreads), f'max storage difference {error:.3g} Eh')
        if spreads[0] > 1.e-10 or spreads[1] > 1.e-6 or spreads[2] < 1.e-3:
            raise AssertionError('CH rotated energies')
    occ = np.array(list(runs['chsign']['occupied'].values()))
    energies = [row['e_internal'] for row in runs['chsign']['cases'].values()]
    print(f'CH phase seeds, final max MO variation {np.ptp(occ, axis=0).max():.3g}, '
          f'DoCEPA range {np.ptp(energies):.3g} Eh')
    if len(energies) != 8 or np.ptp(occ, axis=0).max() > 1.e-9 or np.ptp(energies) > 1.e-10:
        raise AssertionError('phase seed control')

    # This ordering is diagnostic for CH only. Preserve the counterexamples.
    other = json.loads(csf_cepa0.DATA.read_text())
    for name in ('ch2p', 'h5', 'li3'):
        mf, ref, _ = reference(other, name)
        stored = contractions(*doublet_block(mf, ref))[1]
        error = abs(stored-other['cases'][name]['e_internal'])
        print(f'{name} other ++- doublet, storage difference {error:.3g} Eh')
        if error < 1.e-6:
            raise AssertionError('expected a counterexample to the CH ordering')
