"""N2/STO-3G rank checks under root-window and orbital-gauge changes."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import cc, gto, scf

from .eom_ccsd2 import PYSCF
from electrolites.eom_ccsd2 import EOMCCSD2


def check(bond, sector, rotate):
    mol = gto.M(atom=f'N 0 0 0; N 0 0 {bond}', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    _, _, internal, external = mf.stability(internal=True, external=True, return_status=True)
    ref = cc.CCSD(mf, frozen=2)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    obj = PYSCF[sector](ref)
    h = obj.make_imds(eris)
    j = np.column_stack([obj.matvec(row, h) for row in np.eye(obj.vector_size())])
    w, vectors = np.linalg.eig(j)
    order = np.argsort(w.real)
    w = w[order]
    if sector == 'EA':
        # ORCA 7.0.0 prints three roots here even for NRoots 10.
        # Identify its third state independently from the nonzero 1p weight.
        weights = np.linalg.norm(vectors[:ref.t1.shape[1], order], axis=0)**2
        visible = np.flatnonzero(weights > 1e-12)
        assert np.array_equal(visible[:3], [0, 1, 14])
        print('EA', bond, 'rank 15', w[14].real, '1p %', 100*weights[14],
              'max 1p for 3-14', max(weights[2:14]), flush=True)
    model = EOMCCSD2(mf, frozen=2)
    errors = []
    for n in range(1, 7):
        # Use the dense spectrum to identify a cut multiplicity independently.
        stop = np.count_nonzero(w.real <= w[n-1].real + 1e-7)
        assert np.max(abs(w[:stop].imag)) < 1e-9
        for paired, size in ((False, n), (True, stop)):
            x = model.solve(sector, nroots=n, left=paired)
            assert x.converged.all()
            assert_allclose(x.energies, w[:size].real, rtol=0, atol=1e-8)
            errors.append(max(abs(x.energies-w[:size].real)))
            checks = [(j.T, x.vectors)]
            if paired:
                checks.append((j, x.left))
            for op, rows in checks:
                residual = np.linalg.norm(rows @ op - x.energies[:, None]*rows, axis=1)
                assert np.max(residual / np.linalg.norm(rows, axis=1)) < 2e-8
    if rotate:
        # Rotate the occupied and virtual pi pairs through different angles.
        pairs = np.flatnonzero(abs(np.diff(mf.mo_energy[2:])) < 1e-7) + 2
        assert len(pairs) == 2 and pairs[0] < 6 and pairs[1] >= 7
        for theta in np.linspace(0, np.pi/2, 10, endpoint=False):
            alt = mf.copy()
            alt.mo_coeff = mf.mo_coeff.copy()
            for k, t in zip(pairs, (theta, -np.sqrt(2)*theta)):
                rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
                alt.mo_coeff[:, k:k+2] = mf.mo_coeff[:, k:k+2] @ rot
            rotated = EOMCCSD2(alt, frozen=2)
            for paired in (False, True):
                x = rotated.solve(sector, nroots=1, left=paired)
                assert x.converged.all()
                assert_allclose(x.energies, w[:1].real, rtol=0, atol=1e-8)
                errors.append(abs(x.energies[0]-w[0].real))
    print(sector, bond, 'RHF stable (internal, external)', bool(internal), bool(external),
          'solves', len(errors), 'max error', max(errors), 'roots', w[:6].real, flush=True)


if __name__ == '__main__':
    for d in (1.00, 1.05):
        check(d, 'EA', False)
    check(1.60, 'IP', False)
    for d in (1.60, 1.65, 1.70, 1.75, 1.80, 1.85, 1.90, 2.00):
        check(d, 'EE', 1.70 <= d <= 1.90)
    print('all passed')
