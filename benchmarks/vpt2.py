"""VPT2, GVPT2 and NEARIR against ORCA 7 and the published PyVPT2 test values.

python -m benchmarks.vpt2 [case ...]    (stored references, no ORCA needed)
"""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites import anharmonic as an

DATA = Path(__file__).parent/'data'/'vpt2_orca7.json'


def molecule(row):
    """Stored Cartesian or published internal coordinates, spherical basis."""
    if 'zmat' in row:
        mol = gto.M(atom=row['zmat'], basis=row['basis'], verbose=0)
    else:
        mol = gto.M(atom=list(zip(row['atoms'], row['coords_bohr'])), unit='Bohr',
                    basis=row['basis'], spin=row['spin'], verbose=0)
    return mol


def reference(row, gpu=False):
    """Converged Hartree-Fock reference at a stored geometry."""
    mol = molecule(row)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if gpu:
        mf = mf.to_gpu()
    return mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)


def orca_moment(ff, i, j, phases, two_mode):
    """|<ij|mu|0>| with selected terms of the first-order expression.

    phases multiplies the projected dipole derivatives, two_mode removes
    cubic constants with three different modes from combination bands.
    """
    w, m = ff['omega'], len(ff['omega'])
    third = [i, j] if two_mode and i != j else list(range(m))
    value = .5*ff['dipole2'][i, j]*phases[j]
    for k in third:
        value = value + .25*ff['cubic'][i, j, k]*phases[k]*ff['dipole1'][k]*(
            1/(w[i]+w[j]-w[k])-1/(w[i]+w[j]+w[k]))
    return np.linalg.norm(value)/(np.sqrt(2) if i == j else 1)


def overtone_control(ff, *, historical=False):
    """Diagnostic only. See the read-Hessian tests in nearir_xtb_orca.

    The old ratio fit agreed on H2O and H2CO. The signed gap also agrees
    on the independent external Hessians. Neither enters an.nearir.
    """
    w = ff['omega']
    out = []
    for i, wi in enumerate(w):
        k = w <= 1.8*wi if historical else 2*wi-w >= .002
        k[i] = True
        scale = .5*ff['cubic'][i, i, k]*(1/(2*wi-w[k])-1/(2*wi+w[k]))
        mu = .5*(ff['dipole2'][i, i]+scale @ ff['dipole1'][k])/np.sqrt(2)
        out.append(np.linalg.norm(mu))
    return np.array(out)


def compare(name, row):
    ff = an.force_field(reference(row))
    ref = row['vpt2']
    r = an.vpt2(ff, window=0)
    n = len(r['harmonic'])
    print(f'{name}: largest differences from ORCA 7 (cm^-1)')
    print('  harmonic %.4f  fundamentals %.4f  zpe %.4f' % (
        abs(r['harmonic']-ref['harmonic']).max(), abs(r['fundamentals']-ref['fundamentals']).max(),
        abs(r['zpe']-ref['zpe'][0])))
    print('  B_e %.5f  B_0 %.5f' % (abs(r['rotational_e']-ref['b_e']).max(),
                                    abs(r['rotational_0']-ref['b_0']).max()))
    bands = ref['overtones']
    if name != 'nh3':  # constants and bands of degenerate modes depend on their orientation
        print('  alpha %.5f' % abs(r['alpha'].T.ravel()-ref['alpha']).max(),
              ' x %.4f' % max(abs(r['x'][i, j]-v) for i, j, v in ref['x']))
        full = max(abs(orca_moment(ff, i, j, [1]*n, False)-m) for i, j, _, m in bands)
        ansatz = min((max(abs(orca_moment(ff, i, j, p, True)-m) for i, j, _, m in bands), p)
                     for p in product([1, -1], repeat=n) if p[-1] == 1)
        print(f'  overtone and combination moments: {full:.1e} e bohr. Without phi_ijk of three modes '
              f'and with dipole phases {ansatz[1]}: {ansatz[0]:.1e}')
    if 'nearir_0.1' in row:
        near = an.nearir(ff)
        mine = {k: np.linalg.norm(m) for k, m in zip(near['modes'], near['moment'])}
        omitted = overtone_control(ff)
        old = overtone_control(ff, historical=True)
        for q in ('0.5', '0.1'):
            d = {(i, j): m-mine[i, j] for i, j, _, m in row[f'nearir_{q}']}
            err = max(abs(omitted[i]-m) for i, j, _, m in row[f'nearir_{q}'] if i == j)
            print(f'  NEARIR Delq {q}: combinations %.1e, overtones' % max(
                abs(v) for k, v in d.items() if k[0] != k[1]),
                ' '.join(f'{v:.1e}' for k, v in d.items() if k[0] == k[1]),
                f'max with signed-gap diagnostic {err:.1e}, '
                f'change from old ratio fit {abs(old-omitted).max():.1e}')
    if 'fermi_200' in row:
        deperturbed(ff, row['fermi_200'])


def deperturbed(ff, ref):
    """ORCA x_ij with a 200 cm^-1 threshold, before and after one sign change.

    For a resonance w_i + w_j ~ w_k the constants x_ik and x_jk also contain
    the regular term phi^2 / 8(w_i + w_k - w_j) or its partner.
    """
    r = an.vpt2(ff, window=200, martin=0)
    x, w = r['x'].copy(), r['harmonic']
    d = max(abs(x[i, j]-v) for i, j, v in ref['x'])
    x = reverse_partner(ff, x, r['resonances'])
    after = max(abs(x[i, j]-v) for i, j, v in ref['x'])
    print(f'  FermiThreshold 200: x {d:.4f}, with the opposite sign of the regular partner term {after:.4f}')
    print('  deperturbed', r['deperturbed']['energy'][:len(w)].round(2), 'variational',
          r['fundamentals'].round(2), 'ORCA', ref['fundamentals'])


def reverse_partner(ff, x, flags):
    """ORCA diagnostic only. Return altered constants, leaving the input intact."""
    x, w = x.copy(), ff['omega']*an.CM
    for f in flags:
        i, j, k = f['modes']
        phi2 = (ff['cubic'][i, j, k]*an.CM)**2
        for a, b in {(i, j), (j, i)}:
            x[a, k] -= phi2/(4*(w[a]+w[k]-w[b]))
            x[k, a] = x[a, k]
    return x


def sign_diagnostic(ff, result):
    """Effect of reversing the *constant* for one PyVPT2 Fermi-II triple.

    A diagnostic for the published H2CO case, never applied to an energy
    in Electrolites. See docs/M3_VPT2.md for the partial fractions.
    """
    (resonance,) = result['resonances']
    i, j, k = resonance['modes']
    if len({i, j, k}) != 3 or min(np.diff(result['harmonic'])) <= 1.:
        raise ValueError('requires one isolated, nondegenerate Fermi-II triple')
    a, b, c = result['harmonic'][[i, j, k]]
    cubic = ff['cubic'][i, j, k]*an.CM
    return cubic**2*(1/(a+b+c)-1/(a-b+c)-1/(b-a+c))/16


def published(name, row):
    ff = an.force_field(reference(row), gradient_tol=1e-3)
    r = an.vpt2(ff)
    if name == 'hcn':
        # The published test keeps the last three entries of the four modes.
        print('HCN harmonic residuals', r['harmonic'][-3:]-row['harmonic'])
        print('  shifts', r['fundamentals'][-3:]-r['harmonic'][-3:], 'vs', row['shift'])
        return
    print(f'{name}: largest differences from PyVPT2 (cm^-1): harmonic %.4f, GVPT2 shift %.4f, zpe shift %.4f' % (
        abs(r['harmonic']-row['harmonic']).max(),
        abs(r['fundamentals']-r['harmonic']-row['shift']).max(),
        abs(r['zpe_shift']-row['zpe_shift'])))
    if 'deperturbed' in row:
        n = len(r['harmonic'])
        err = abs(r['deperturbed']['energy'][:n]-r['harmonic']-row['deperturbed']).max()
        delta = sign_diagnostic(ff, r)
        print('  deperturbed shift %.6f, ZPE shift %+.6f, sign diagnostic %+.6f, '
              'sum %+.6f vs published %+.6f' % (
                  err, r['zpe_shift'], delta, r['zpe_shift']+delta, row['zpe_shift']))


if __name__ == '__main__':
    data = json.loads(DATA.read_text())
    chosen = sys.argv[1:]
    for key, item in data['cases'].items():
        if not chosen or key in chosen:
            compare(key, item)
    for key, item in data['pyvpt2']['cases'].items():
        if not chosen or 'py-'+key in chosen:
            published(key, item)
