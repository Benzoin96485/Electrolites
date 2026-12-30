"""Isolate CCSD fitting errors in He with the Fock matrix held fixed.

    python -m benchmarks.ucim_fit
"""
from pyscf import ao2mo, df, fci, gto, scf

from electrolites.ucim import UCIM


def helium():
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    c, n = mf.mo_coeff, mol.nao
    f = c.T @ mf.get_fock() @ c

    def corr(g):
        h = f-2*g[:, :, 0, 0]+g[:, 0, 0, :]
        e = fci.direct_spin0.kernel(h, g, n, (1, 1), tol=1e-14)[0]
        return e-(2*h[0, 0]+g[0, 0, 0, 0])

    def cc(basis=None):
        opts = dict(auxbasis=basis) if basis else dict(integrals='exact')
        x = UCIM(mf.to_uhf(), 'uccsd', **opts)
        x.conv_tol, x.conv_tol_normt = 1e-12, 1e-10
        return x.kernel().parts

    exact = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
    full = corr(exact)
    ref = cc()
    for name in ('cc-pvdz-ri', 'cc-pvtz-ri', 'cc-pvqz-ri'):
        fit = ao2mo.restore(1, df.DF(mol, name).ao2mo(c), n)
        v = (slice(1, None),)*4
        a, b = exact.copy(), fit.copy()
        a[v], b[v] = fit[v], exact[v]
        got, target = cc(name), corr(fit)
        yield dict(auxbasis=name, fci=full, exact_error=ref['ccsd']-full,
                   fitted_error=got['ccsd']-target, mp2_change=got['mp2']-ref['mp2'],
                   cc_change=target-full, vvvv_only=corr(a)-full,
                   vvvv_restored=corr(b)-full, vvvv_max=abs(fit[v]-exact[v]).max())


if __name__ == '__main__':
    for row in helium():
        print(row['auxbasis'], *[f'{k}={float(v):.12g}' for k, v in row.items() if k != 'auxbasis'])
