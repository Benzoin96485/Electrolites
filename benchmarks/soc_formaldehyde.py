"""SCF checks against Vahtras et al., JCP 97 (1992) 9178, Tables I and II.

    python -m benchmarks.soc_formaldehyde [--gpu] [A-planar B-tilted ...]

All roots are symmetry selected in a dense spin-free host calculation.
The optional device run moves those same orbitals and amplitudes to the
GPU for the SOC response. No literature quantity is used to select a root.
"""
import argparse

import numpy as np
from pyscf import ao2mo, gto, scf, symm

from electrolites import soc_response, soc_td

# Tabulated SCF energy (hartree), high-temperature lifetime (s), and
# absolute moments in 1e-3 bohr in xx, yy, yz, zy, zz order (spin first).
DATA = {
    'A-planar': (.1265, .0129, (.071, .144, 0., 0., 2.311)),
    'A-tilted': (.0823, .0215, (.008, .160, .113, .700, 3.341)),
    'B-planar': (.1251, .0139, (.080, .151, 0., 0., 2.260)),
    'B-tilted': (.0815, .0243, (.009, .153, .101, .685, 3.186)),
}


def geometry(key):
    """Section IV.A. Positive tilt rotates the methylene group about x."""
    level, form = key.split('-')
    tilt, ch, co, hch = ((38.5, 1.10, 1.28, 116.5) if form == 'tilted'
                         else (0., 1.12, 1.21, 115.))
    angle, half = np.deg2rad([tilt, hch/2])
    x = ch*np.sin(half)
    y = ch*np.cos(half)*np.sin(angle)
    z = -ch*np.cos(half)*np.cos(angle)
    atom = [('C', (0., 0., 0.)), ('O', (0., 0., co)),
            ('H', (x, y, z)), ('H', (-x, y, z))]
    light, heavy = ('2s1p', '3s2p1d') if level == 'A' else ('3s2p1d', '4s3p2d1f')
    basis = {s: 'roos-tz@'+(light if s == 'H' else heavy) for s in 'HCO'}
    return gto.M(atom=atom, basis=basis, symmetry=True, verbose=0)


def triplet(key):
    """Lowest 3A2 (planar) or 3A" (tilted) root, with full-space residual."""
    mol = geometry(key)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=160)
    if not mf.converged:
        raise ArithmeticError('RHF did not converge')
    norm = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))
    if not np.isfinite(norm) or norm > 2.e-9:
        raise ArithmeticError(f'RHF gradient is {norm:g}')
    c, eps = mf.mo_coeff, mf.mo_energy
    labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, c)
    label = 'A2' if key.endswith('planar') else 'A"'
    irrep = symm.irrep_name2id(mol.groupname, label)
    o, n = mol.nelectron//2, mol.nao
    v = n-o
    keep = np.flatnonzero((labels[:o, None] ^ labels[o:]) == irrep)
    eris = ao2mo.general(mol, (c[:, :o], c, c, c), compact=False).reshape(o, n, n, n)
    a = np.diag((eps[o:]-eps[:o, None]).ravel())
    a -= eris[:, :o, o:, o:].transpose(0, 2, 1, 3).reshape(o*v, o*v)
    b = -eris[:, o:, :o, o:].transpose(0, 3, 2, 1).reshape(o*v, o*v)
    # Report instabilities in every sector even when the desired block is stable.
    lower = np.linalg.cholesky(a-b)
    minimum = np.linalg.eigvalsh(lower.T @ (a+b) @ lower)[0]
    p = np.ix_(keep, keep)
    e, x, y = soc_td._diagonalize(a[p], b[p], False, 1, np, 1.e-9)
    full = np.zeros((2, o*v))
    full[:, keep] = np.stack((x[:, 0], y[:, 0]))
    xx, yy = full
    error = np.linalg.norm([a @ xx+b @ yy-e*xx, a @ yy+b @ xx+e*yy])
    if not np.isfinite(error) or error > 1.e-9:
        raise ArithmeticError(f'{key} response residual {error}')
    td = mf.TDHF().set(singlet=False, nstates=1)
    td.xy = [tuple(full.reshape(2, o, v)/np.sqrt(2.))]
    td.e, td.converged = e, np.array([True])
    return td, label, minimum, error


def to_device(td):
    """Use the selected CPU root without a second orbital optimization."""
    import cupy as cp
    mf = td._scf
    mol = mf.mol.copy()
    mol.symmetry = False
    base = scf.RHF(mol)
    for name in ('mo_coeff', 'mo_energy', 'mo_occ', 'converged', 'e_tot'):
        setattr(base, name, getattr(mf, name))
    out = base.to_gpu().TDHF().set(singlet=False, nstates=1)
    out.e, out.converged = td.e, td.converged
    out.xy = [tuple(cp.asarray(t) for t in pair) for pair in td.xy]
    return out


def compare(key, gpu=False):
    td, label, minimum, residual = triplet(key)
    if gpu:
        td = to_device(td)
    print(f'{key} 3{label} min(w²) {minimum:+.7f} residual {residual:.1e}', flush=True)
    energy, lifetime, moments = DATA[key]
    for method in ('exact', 'breit-pauli'):
        result = soc_response.moments(td, method=method, tol=5.e-10)
        e = result.energies[0]
        tau = result.lifetimes()[0]
        mu = 1.e3*abs(result.length[0])
        row = mu[[0, 1, 1, 2, 2], [0, 1, 2, 1, 2]]
        delta = np.max(abs(row-moments))
        tx, ty, tz = 1/result.rates()[0]
        print(f'  {method:11s} E={e:.8f} |dE|={abs(e-energy):.3g} '
              f'tau={tau:.8f} relative={tau/lifetime-1:+.3%} '
              f'sublevels=({tx:.6g},{ty:.6g},{tz:.6g}) '
              f'|mu|={row.round(6)} max|delta|={delta:.6g}', flush=True)
        if not np.isfinite([tau, tx, ty, tz, delta]).all():
            raise ArithmeticError('nonfinite moments or lifetimes')
    return result, minimum


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for name in args.names or DATA:
        compare(name, args.gpu)
