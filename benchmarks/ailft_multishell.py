"""Complete spin manifolds in a small ligand field, used for operator checks."""
import numpy as np
from pyscf import gto, scf

from electrolites import ailft_shells as sh, ailft_three as three


def system(labels=('1s', '2p'), *, ext=True, fitted=False, x2c=False, **opts):
    """An asymmetric ligand arrangement, plus an option with no external orbitals."""
    shells = three.layout(labels) if len(labels) == 3 else sh.layout(labels)
    basis = {'Ti': [[s.ell, [2.3-.5*s.ell, 1.]] for s in shells]}
    atom = 'Ti 0 0 0'
    if ext:
        atom += '; H .78 .22 .12; H -.48 .38 -.61; H .27 -.55 .56'
        basis['H'] = [[0, [.58, 1.]]]
    mol = gto.M(atom=atom, basis=basis, spin=2, charge=23 if ext else 20, parse_arg=False, verbose=0)
    mf = scf.ROHF(mol)
    if x2c:
        mf = mf.sfx2c1e()
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mo = np.linalg.inv(np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp')).T)
    columns = {s.label: list(range(s.start, s.start+s.size)) for s in shells}
    kernel = three.three_shell if len(labels) == 3 else sh.two_shell
    return mf, kernel(mf, mo, columns, 2, **opts)


def check_shells(labels, model, *, backend='cpu', fitted=False, **options):
    """Compare the matrix fit against a direct spin-pure least squares solve."""
    from electrolites import ailft_multistate as am
    mf, r = system(labels, fitted=fitted)
    q = am.multistate(mf, r, model=model, backend=backend, **options)
    errors = direct(q.fit, q.hamiltonian)
    de = max(abs(q.fit.energies[s]+r.ecore-e).max() for s, e in q.energies.items())
    off = max(abs(h-np.diag(np.diag(h))).max() for h in q.heff.values())
    print(labels, model, options, 'rank', q.fit.rank, 'spectrum', de, 'max coupling', off,
          'parameters, RMS', errors, flush=True)
    return q, de, off, errors


def direct(field, matrices):
    """Fit all entries using full PySCF determinant matrices in a pure spin basis."""
    from pyscf import fci
    from electrolites import ailft

    n = field.v.shape[0]
    ops = sh.slater_operators(field.shells)
    i, j = np.tril_indices(n)
    names = list(ops)
    values = np.r_[field.v[i, j], [field.slater[k] for k in names]]
    if not np.isfinite(values).all():
        raise ValueError('use a fit with uniquely determined parameters')
    free = np.r_[np.ones(len(i), dtype=bool), [k not in field.fixed for k in names]]
    zero = np.zeros_like(values)
    zero[~free] = values[~free]

    def column(row):
        h = np.zeros((n, n))
        h[i, j] = h[j, i] = row[:len(i)]
        v = sum(x*ops[k] for x, k in zip(row[len(i):], names))
        out = []
        for spin in matrices:
            ne = ailft._strings(n, field.nelec, spin)
            u = ailft._spin_basis(n, ne)
            address, a = fci.direct_spin1.pspace(h, v, n, ne, np=len(u))
            out.append((u[address].T @ a @ u[address]).ravel())
        return np.concatenate(out)

    design = np.column_stack([column(unit) for unit in np.eye(len(values))[free]])
    target = np.concatenate([a.ravel() for a in matrices.values()])-column(zero)
    x = np.linalg.lstsq(design, target, rcond=None)[0]
    rms = np.sqrt(np.mean((design @ x-target)**2))
    return float(abs(values[free]-x).max()), float(abs(field.matrix_rms-rms))


def vf3():
    """Add a projected 4s orbital to the one-shell field of distorted VF3."""
    from electrolites import ailft, ailft_multistate as am
    mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
                basis='sto-3g', spin=2, verbose=0, parse_arg=False)
    mf = scf.ROHF(mol).newton().run(conv_tol=1.e-11)
    r = ailft.ailft(mf, 2, conv_tol=1.e-10, conv_tol_grad=1.e-6)
    s = mol.intor_symmetric('int1e_ovlp')
    occ = np.hstack((r.core, r.active))
    w = np.eye(len(s))[:, mol.search_ao_label('0 V 4s')]
    w -= occ @ (occ.T @ s @ w)
    w /= np.sqrt(w.T @ s @ w)
    mo = am._complete(mol, np.hstack([occ, w]))
    col = {'3d': list(range(r.core.shape[1], occ.shape[1])), '4s': [occ.shape[1]]}
    field = sh.two_shell(mf, mo, col, 2)
    for model in ('dcd-cas2', 'qd-nevpt2'):
        q = am.multistate(mf, field, model=model)
        print(model, q.fit.slater, q.fit.matrix_rms, direct(q.fit, q.hamiltonian), flush=True)


if __name__ == '__main__':
    for labels in [('1s', '2p'), ('1s', '3d'), ('1s', '2p', '3d')]:
        for model in ('dcd-cas2', 'qd-nevpt2'):
            check_shells(labels, model)
