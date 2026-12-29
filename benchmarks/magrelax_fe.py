"""Spin-phonon step and bath sensitivity of [FeCl4]- at fixed geometry.

Example: python -m benchmarks.magrelax_fe "$SCRATCH/new-fe-directory"
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.linalg import block_diag

from electrolites import magrelax, qdpt

FIELD = [.123, .056, .31]
ROOTS = {2.5: 1, 1.5: 24}


def _fit(mf):
    return mf.density_fit(auxbasis="def2-universal-jkfit")


def prepare():
    xyz = Path(__file__).parent / "molecules" / "tmc_fecl4.xyz"
    m = gto.M(atom=str(xyz), charge=-1, spin=5, basis="def2-svp", verbose=0, max_memory=9000)
    uhf = _fit(scf.UHF(m)).run(conv_tol=1e-10, conv_tol_grad=1e-7, max_cycle=100)
    if not uhf.converged:
        raise RuntimeError("UHF reference did not converge")
    seed = _fit(scf.ROHF(m))
    seed.conv_check = False
    seed.conv_tol, seed.conv_tol_grad, seed.max_cycle = 1e-10, 1e-7, 110
    seed.kernel(dm0=np.asarray(uhf.make_rdm1()))
    if not seed.converged:
        raise RuntimeError("ROHF seed did not converge")
    driver = uhf.Hessian()
    driver.auxbasis_response = 2
    h = driver.kernel()

    def solve(mol):
        c = scf.addons.project_mo_nr2nr(m, seed.mo_coeff, mol)
        d, x = np.linalg.eigh(c.T @ mol.intor_symmetric("int1e_ovlp") @ c)
        c = c @ ((x/np.sqrt(d)) @ x.T)
        mf = _fit(scf.ROHF(mol))
        mf.max_cycle = 100
        mf.conv_check = False   # keep the DIIS solution at tight gradient tolerance
        mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-8
        mf.direct_scf, mf.diis_space = False, 12
        mf.kernel(dm0=mf.make_rdm1(c, seed.mo_occ))
        if not mf.converged:
            raise RuntimeError("ROHF did not converge")
        return qdpt.casci(mf, 5, 5, ROOTS, method="ri1x")

    return solve(m), h, solve


def analyze(model):
    print("T/K  bath  fwhm  single  double  combined  magnetic integral/s  far fraction")
    for shape in ("lorentzian", "damped"):
        for width in (3., 10., 30.):
            rows = model.sweep([1., 5., 20., 100.], field=FIELD, min_gap=.001,
                               fwhm=width, shape=shape, raman=magrelax.RamanGrid(1, 800, 1600))
            for r in rows:
                print(r.total.temperature, shape, width, r.one_phonon.gap_rate,
                      r.two_phonon.gap_rate, r.gap_rate, r.magnetic_correlation().integral_time,
                      r.channels().fraction(minimum=10.), flush=True)


def sensitivity(model):
    """Repeat the zero-field test after independent unitary rotations of each pair."""
    rng = np.random.default_rng(128)

    def rotate():
        z = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
        return np.linalg.qr(z)[0]

    for index in range(3):
        u = np.eye(6) if not index else block_diag(*[rotate() for _ in range(3)])
        m = magrelax.SpinPhononModel(model.energies_cm, model.frequency_cm,
                                     u.conj().T @ model.coupling_cm @ u,
                                     u.conj().T @ model.moment @ u)
        for shape in ("damped", "lorentzian"):
            args = dict(shape=shape, min_gap=.001, raman=magrelax.RamanGrid(1, 800, 1600))
            p = m.rates(20, **args)
            q = m.secular(20, **args)
            print("zero field", index, shape, p.gap_rate,
                  p.magnetic_correlation(FIELD).integral_time,
                  q.magnetic_correlation(FIELD).integral_time)
    for shape in ("damped", "lorentzian"):
        for n, lo, width in [(800, 1, 1), (1600, 1, 1), (3200, 1, 1), (1600, .5, 1),
                             (1600, 2, 1), (1600, 1, .5), (1600, 1, 2)]:
            grid = magrelax.RamanGrid(lo, 800, n, width)
            r = model.rates(20, field=FIELD, min_gap=.001, shape=shape, raman=grid)
            print("Raman", shape, n, lo, width, r.two_phonon.gap_rate)


def run(directory, steps):
    directory.mkdir(parents=True)
    ref, h, solve = prepare()
    print("levels/cm^-1", ref.levels_cm[:8], flush=True)
    for step in steps:
        out = magrelax.qdpt_derivatives(ref, h, solve, levels=6, step=step)
        model = out.model
        print("step", step, "minimum overlap", out.overlaps.min(), flush=True)
        print("frequencies/cm^-1", model.frequency_cm)
        print("vertex norms/cm^-1", np.linalg.norm(model.coupling_cm, axis=(1, 2)))
        model.save_npz(directory / f"fe_{step}.npz")
        analyze(model)
        if step == .01:
            sensitivity(model)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory on scratch")
    parser.add_argument("--steps", type=float, nargs="+", default=[.02, .01, .005])
    args = parser.parse_args()
    run(args.directory, args.steps)
