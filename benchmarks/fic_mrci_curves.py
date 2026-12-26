"""Spectroscopic constants of HF and N2 (Sivalingam et al. 2016, Tables VI, VII).

The JSON file holds all-electron def2-TZVP energies at the distances of the
article: FIC-MRCI of ORCA 7.0.0 and uncontracted MRCI of electrolites.mrci.

    python benchmarks/fic_mrci_curves.py [run]

With "run" the uncontracted energies of HF are computed again.
"""
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name('data') / 'fic_mrci_curves.json'
BOHR, CM, EV, AMU = .529177210903, 219474.63, 27.211386, 1822.888486
MASS = {'exact': {'HF': 1.00782503*18.99840316/20.00622819, 'N2': 14.0030740/2},
        'integer': {'HF': 19/20, 'N2': 7.}}
FITS = (('article', 8, 'integer', 0., 9.), ('ninth degree', 9, 'integer', 0., 9.),
        ('local', 8, 'exact', .75, 1.35))


def constants(r, e, mu, degree, e_inf):
    """Re (Angstrom), D0 (eV), omega_e and omega_e x_e (1/cm) of a polynomial fit."""
    c = np.polynomial.Polynomial.fit(r, e, degree)
    x = c.deriv().roots()
    x = x[(abs(x.imag) < 1e-9) & (x.real > min(r)) & (x.real < 1.3)].real
    x = x[np.argmin(c(x))]
    k2, k3, k4 = (c.deriv(n)(x)*BOHR**n for n in (2, 3, 4))
    mu, x0 = mu*AMU, x/BOHR
    w = np.sqrt(k2/mu)
    wx = (5/4*(k3*x0/3/k2)**2 - k4*x0**2/12/k2)*1.5/(2*mu*x0**2)
    return x, (e_inf - c(x) - w/2 + wx/4)*EV, w*CM, wx*CM


def uncontracted(distances):
    """Uncontracted MRCI and CASSCF energies of HF, CAS(8,5), all electrons."""
    from pyscf import gto, mcscf, scf
    from electrolites import mrci
    out, mo, last = [], None, None
    for r in distances:
        mol = gto.M(atom=f'F 0 0 0; H 0 0 {r}', basis='def2-tzvp', verbose=0)
        mc = mcscf.CASSCF(scf.RHF(mol).run(), 5, 8)
        mc.fix_spin_(ss=0)
        mc.conv_tol, mc.max_cycle_macro = 1e-10, 100
        mc.kernel(None if mo is None else mcscf.project_init_guess(mc, mo, prev_mol=last))
        mo, last = mc.mo_coeff, mol
        out.append(float(mrci.kernel(mc, 5, 8, {0: 1}, mo_coeff=mo).e_tot[0]))
    return out


if __name__ == '__main__':
    for case in json.loads(DATA.read_text()):
        r, e, name = np.array(case['r']), np.array(case['e']), case['molecule']
        if 'run' in sys.argv[1:] and case['method'] == 'UC-MRCI':
            new = np.array(uncontracted(r))
            print('largest change of the stored energies: %.1e Eh' % abs(new - e).max())
            e = new
        print(name, case['method'])
        print('  %-14s Re %.4f  D0 %.2f  we %.1f  wexe %.1f' % ('published', *case['published']))
        for label, degree, mass, lo, hi in FITS:
            s = (r > lo) & (r < hi)
            print('  %-14s Re %.4f  D0 %.2f  we %.1f  wexe %.1f' % (
                label, *constants(r[s], e[s], MASS[mass][name], degree, e[-1])))
