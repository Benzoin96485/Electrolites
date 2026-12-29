"""Reproduce four molecular K edges from de Moura and Sokolov, Table 1.

    python -m benchmarks.uadc_cvs_x2c /path/to/cfour-basis-pages

See docs/M1_UADC_CVS.md for the source pages. This optional benchmark
only reads local data. It does not download or redistribute basis sets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

from .uadc import cpu


def read_cfour_x2c(directory, atom):
    """Read the specific recontracted correlation-consistent CFOUR tables."""
    element = dict(H='Hydrogen', F='Fluorine', O='Oxygen', C='Carbon')[atom]
    path = directory / f'{element}.html'
    name = atom + (':PVTZ-X2C' if atom == 'H' else ':PCVTZ-X2C')
    _, found, rest = path.read_text().partition(name)
    if not found:
        raise ValueError(f'missing {name} on {path}')
    block = rest.partition('<pre>')[2].partition('</pre>')[0].strip()
    count, ls, nctr, nprim, *rows = block.splitlines()
    count = int(count)
    angular, contractions, primitives = (list(map(int, line.split()))[:count]
                                        for line in (ls, nctr, nprim))
    expected = [3, 2, 1] if atom == 'H' else [6, 5, 3, 1]
    if (angular != list(range(len(expected))) or contractions != expected
            or len(primitives) != count or any(p <= 0 for p in primitives)):
        raise ValueError(f'unexpected angular contractions in {name}')
    # Each angular block holds all primitive exponents followed by the
    # row-major coefficient matrix (primitives x contractions).
    data = np.array(' '.join(rows).split(), dtype=float)
    size = sum(p*(c+1) for p, c in zip(primitives, contractions))
    if data.size != size or not np.isfinite(data).all():
        raise ValueError(f'invalid coefficient block in {name}')
    shells = []
    for am, p, c in zip(angular, primitives, contractions):
        coefficients = data[p:p*(c+1)].reshape(p, c)
        shells.append([am, *np.column_stack((data[:p], coefficients)).tolist()])
        data = data[p*(c+1):]
    return shells


def main():
    from electrolites.uadc_cvs import CVSIP

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    # Liu et al., DOI 10.1021/acs.jctc.8b01160.s001, Table S1 (bohr).
    # Reference eV values are the SR-ADC(2) column of de Moura and
    # Sokolov, DOI 10.1039/D1CP05476G, Table 1, displayed at 0.01 eV.
    cases = [('HF', 'H 0 0 1.64523; F 0 0 -.08728', [691.99]),
             ('H2O', 'O 0 0 .12441; H 0 1.42689 -.98721; H 0 -1.42689 -.98721', [538.68]),
             ('CO', 'C 0 0 1.21815; O 0 0 -.91390', [540.95, 298.58])]
    for label, atom, table in cases:
        elements = sorted({site.split()[0] for site in atom.split(';')})
        basis = {s: read_cfour_x2c(args.directory, s) for s in elements}
        mol = gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0)
        mf = scf.RHF(mol).sfx2c1e().run(conv_tol=1.e-12).to_uhf()
        for ncvs, target in enumerate(table, 1):
            solver = CVSIP(mf, ncvs=ncvs)
            solver.tol_residual = 1.e-9
            solver.kernel(nroots=2)
            ref = cpu(mf, 'ip', None)
            ref.ncvs = ncvs
            e, _, p, _ = ref.kernel(nroots=2)
            ev = solver.E * HARTREE2EV
            print(label, json.dumps(dict(ncvs=ncvs, nao=mol.nao, target_ev=target,
                                         computed_ev=ev.tolist(), poles=solver.P.tolist(),
                                         dE=max(abs(solver.E-e)), dP=max(abs(solver.P-p)),
                                         residual=max(solver.residual))))
            np.testing.assert_allclose(ev, target, atol=.005, rtol=0.)
            np.testing.assert_allclose(solver.E, e, atol=1.e-9, rtol=0.)
            np.testing.assert_allclose(solver.P, p, atol=1.e-8, rtol=0.)


if __name__ == '__main__':
    main()
