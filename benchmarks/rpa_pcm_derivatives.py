"""Independent field and geometry derivatives on native PCM and SMD grids."""
import argparse
from dataclasses import dataclass

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.rpa import GEOM
from electrolites._population import host
from electrolites.rpa import RPA


@dataclass(frozen=True)
class Case:
    mol: str
    model: str
    xc: str | None = None
    sigma: str | None = None
    fit: bool = False
    frozen: int = 0
    exx: str = 'scf'
    liquid: str = 'water'


CASES = {
    'rhf': Case('water', 'C-PCM'),
    'uhf': Case('NH2', 'IEF-PCM', frozen=1),
    'rks': Case('water', 'COSMO', 'pbe', 'PBE_S1', frozen=1),
    'uks': Case('NH2', 'SS(V)PE', 'pbe0', fit=True),
    'meta': Case('water', 'C-PCM', 'tpss', 'TPSS_W1', exx='fit'),
    'rsh': Case('NH2', 'C-PCM', 'camb3lyp'),
    'smd-rhf': Case('water', 'SMD'),
    'smd-uhf': Case('NH2', 'SMD', fit=True, exx='exact'),
    'smd-rks': Case('water', 'SMD', 'pbe0', 'PBE0_S2', fit=True, frozen=1),
    'smd-uks': Case('NH2', 'SMD', 'pbe', 'PBE_W1', liquid='acetonitrile'),
}

AUX = 'def2-svp-ri'
DR = np.array([[.6, -.4, .5], [.3, -.1, -.5], [-.3, .5, .4]])
DR /= np.linalg.norm(DR)
DF = np.array([1., 2., -3.])/np.sqrt(14.)


def reference(c, *, gpu=False, step=0., field=0., basis='6-31g', level=1):
    spin, geom = GEOM[c.mol]
    m = gto.M(atom=geom, spin=spin, basis=basis, verbose=0)
    if step:
        m.set_geom_(m.atom_coords()+step*DR, unit='Bohr')
    if c.xc:
        mf = dft.UKS(m, xc=c.xc) if spin else dft.RKS(m, xc=c.xc)
        mf.grids.level, mf.small_rho_cutoff = level, 0.
    else:
        mf = scf.UHF(m) if spin else scf.RHF(m)
    if c.fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if gpu:
        mf = mf.to_gpu()
    if c.model == 'SMD':
        mf = mf.SMD()
        mf.with_solvent.solvent = c.liquid
        mf.with_solvent.sasa_ng = 110
    elif c.model != 'vac':
        mf = mf.PCM()
        mf.with_solvent.set(method=c.model, eps=78.3553, lebedev_order=11,
                            surface_discretization_method='ISWIG')
    if field:
        op = field*np.einsum('x,xpq->pq', DF, m.intor('int1e_r'))
        if gpu:
            import cupy
            op = cupy.asarray(op)
        h = mf.get_hcore() + op
        v = m.energy_nuc() - field*(m.atom_charges() @ m.atom_coords() @ DF)
        mf.get_hcore = lambda *args: h
        mf.energy_nuc = lambda: v
    mf.set(conv_tol=1.e-12, conv_tol_grad=1.e-8, direct_scf_tol=1.e-13, max_cycle=150)
    if gpu:
        # Each displacement uses a fresh, full precision Fock build. In a
        # tight energy difference an accumulated SCF error can dominate h^4.
        from electrolites.scf_recovery import strict_builds
        with strict_builds(mf, full_fock=True):
            mf.kernel()
    else:
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'parent SCF failed for {c}')
    return mf


def solve(case, **kw):
    c = CASES[case]
    return RPA(reference(c, **kw), auxbasis=AUX, nw=24, x0=2.5, sigma=c.sigma,
               frozen=c.frozen, exx=c.exx).run()


def differences(f, h):
    d, e = [(f(t)-f(-t))/(2*t) for t in (2*h, h)]
    return np.array([d, e, (4*e-d)/3])


def compare(case, gpu=False, *, grid_response=True, **kw):
    """Reoptimize reference, correlation energy and cavity at all eight offsets."""
    def energy(**options):
        return solve(case, gpu=gpu, **kw, **options).e_tot

    mp = solve(case, gpu=gpu, **kw)
    g = mp.gradient(grid_response=grid_response)
    mu = mp.dip_moment()
    de = differences(lambda h: energy(step=h), .001)
    df = -differences(lambda f: energy(field=f), .0005)
    rs = np.asarray([(g*DR).sum()-de, mu @ DF-df])
    print(case, 'gpu' if gpu else 'cpu', 'E', mp.e_tot, 'dE/dR', (g*DR).sum(),
          'dipole', mu @ DF, 'translation', max(abs(g.sum(0))),
          'analytic - FD (2h, h, extrap.)', rs.ravel(), flush=True)
    return rs, g, mu, host(mp.make_rdm1())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fixed-grid', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = parser.parse_args()
    for label in args.cases:
        compare(label, args.gpu, grid_response=not args.fixed_grid)
