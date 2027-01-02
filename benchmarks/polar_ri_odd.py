"""Length and velocity tensors from dense Casida modes with fitted interactions."""
import argparse
import json

import numpy as np
from pyscf import df, dft, gto, scf, tdscf

from electrolites import multipole as mp
from .ump2_ri_shielding import NH2

WATER = 'O 0 0 0; H 0 -1.43 1.11; H .19 1.43 1.11'
CASES = [(None, 0), (None, 1), ('pbe', 1), ('pbe0', 0), ('pbe0', 1),
         ('camb3lyp', 0), ('camb3lyp', 1), ('tpss', 0), ('tpssh', 1)]
FREQ = (0., 1.e-10, .04, .14j)


def system(only=False, xc=None, spin=1, *, basis='sto-3g'):
    m = gto.M(atom=NH2 if spin else WATER, unit='bohr', basis=basis, spin=spin, verbose=0)
    if xc is None:
        mf = (scf.UHF if spin else scf.RHF)(m)
    else:
        mf = (dft.UKS if spin else dft.RKS)(m, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    return mf


def delta(mf, omega):
    """Replace a conventional interaction by its explicit auxiliary representation."""
    m = mf.mol
    aux = df.make_auxmol(m, mf.with_df.auxbasis)
    with m.with_range_coulomb(omega), aux.with_range_coulomb(omega):
        metric = aux.intor('int2c2e')
        b = df.incore.aux_e2(m, aux).reshape(m.nao**2, aux.nao)
        fitted = b @ np.linalg.solve(metric, b.T)
        return fitted.reshape((m.nao,)*4)-m.intor('int2e')


def modes(mf, *, odd_correction=None, operators=None, momentum=None):
    """Dense Casida modes in occupied-major order for both spin sectors."""
    m = mf.mol
    restricted = mf.mo_occ.ndim == 1
    if restricted:
        cf, occ = [mf.mo_coeff], [mf.mo_occ]
        a, b = tdscf.rhf.get_ab(mf)
        f = 2
        n = int(np.prod(a.shape[:2]))
        a, b = a.reshape(n, n), b.reshape(n, n)
    else:
        def assemble(blocks):
            aa, ab, bb = blocks
            na, nb = int(np.prod(aa.shape[:2])), int(np.prod(bb.shape[:2]))
            cross = ab.reshape(na, nb)
            return np.block([[aa.reshape(na, na), cross], [cross.T, bb.reshape(nb, nb)]])

        cf, occ = mf.mo_coeff, mf.mo_occ
        a, b = (assemble(z) for z in tdscf.uhf.get_ab(mf))
        f = 1
    # PySCF get_ab supplies orbital gaps, semilocal Hessian and *conventional*
    # interactions at the fitted orbitals. Only replace the interaction terms.
    even, odd = a+b, a-b
    blocks = [np.einsum('pa,qi->iapq', c[:, w == 0], c[:, w > 0]).reshape(-1, m.nao, m.nao)
              for c, w in zip(cf, occ)]
    transitions = np.vstack(blocks)
    if getattr(mf, 'with_df', None) is not None:
        j = delta(mf, 0.)
        even += 2*f*np.einsum('ipq,pqrs,jrs->ij', transitions, j, transitions, optimize=True)
        if not mf.only_dfj:
            omega, alpha, hyb = (mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=m.spin)
                                 if hasattr(mf, 'xc') else (0., 1., 1.))
            k = hyb*j
            if omega and alpha != hyb:
                k += (alpha-hyb)*delta(mf, omega)
            start = 0
            for t in blocks:
                idx = slice(start, start+len(t))
                for mat, sign in [(even, 1), (odd, -1)]:
                    r = t+sign*t.transpose(0, 2, 1)
                    mat[idx, idx] -= np.einsum('ipq,prsq,jrs->ij', t, k, r, optimize=True)
                start += len(t)
    if odd_correction is not None:
        odd += odd_correction
    chol = np.linalg.cholesky(odd)
    squared, v = np.linalg.eigh(chol.T @ even @ chol)

    def project(matrix):
        return np.einsum('xpq,ipq->xi', matrix, transitions)
    if operators is None:
        operators = m.intor('int1e_r', comp=3)
    d = project(operators) @ chol @ v
    if momentum is None:
        momentum = m.intor('int1e_ipovlp', comp=3)
    p = np.linalg.solve(chol, project(momentum).T).T @ v
    return squared, d, p, 2*f


def spectral(data, freq):
    sq, r, p, factor = data
    w = factor/(sq-(freq**2).real)
    return dict(velocity_static=factor*p @ p.T, velocity=(p*(sq*w)) @ p.T,
                modified_velocity=(p*w) @ p.T, length_velocity=(r*w) @ p.T,
                dipole_dipole=(r*w) @ r.T)


def check(only=False, xc=None, spin=1, *, gpu=False, basis='sto-3g', frequencies=FREQ):
    mf = system(only, xc, spin, basis=basis)
    data = modes(mf)
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401

        xc_omega.apply()
        mf = mf.to_gpu()
    errors = {}
    for freq in frequencies:
        expected = spectral(data, freq)
        x = mp.polarizability(mf, freq, velocity=True)
        for key, tensor in expected.items():
            error = abs(x[key]-tensor).max()
            errors[key] = max(errors.get(key, 0.), float(error))
        errors['residual'] = max(errors.get('residual', 0.), x['velocity_residual'], x['residual'])
    return dict(only_dfj=only, xc=xc, spin=spin, basis=basis, gpu=gpu, **errors)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--xc')
    cli.add_argument('--spin', type=int, choices=(0, 1), default=1)
    cli.add_argument('--basis', default='sto-3g')
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
