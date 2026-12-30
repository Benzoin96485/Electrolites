"""Lowest singlets of CH2S and P4 at PBE0/TZVP (docs/M6_STDA.md).

    python -m benchmarks.stda_literature [--gpu]
    python -m benchmarks.stda_literature --conventional
"""
import argparse
import json

from pyscf import dft, tdscf
from pyscf.data.nist import HARTREE2EV

from electrolites import stda
from electrolites._mossbauer_basis import romelt_basis

from .cas_xray import molecule


# Angstrom, ORCA 7.0.0 TPSS D3BJ def2-TZVP def2/J TightOpt VeryTightSCF DefGrid3.
# Keep the small deviations from exact symmetry for the P4 selection test.
GEOMETRIES = {
    'CH2S': """S -0.00000000001101 -0.00000000001363  1.62796752473332
C  0.00000000000865  0.00000000005031  0.01556061716321
H  0.92418167276875 -0.00000000001834 -0.56776407095879
H -0.92418167276638 -0.00000000001834 -0.56776407093773""",
    'P4': """P  0.77825844341800  0.77825844346392  0.77825844292116
P -0.77825844334006 -0.77825844330158  0.77825844268088
P  0.77825844329033 -0.77825844341418 -0.77825844284322
P -0.77825844336827  0.77825844325184 -0.77825844275882""",
}


def _line(name, mode, energy, printed):
    return dict(molecule=name, mode=mode, energy_ev=energy.tolist(),
                centroid_ev=float(energy.mean()), printed_ev=printed,
                error_ev=float(energy.mean()-printed))


def compare(gpu=False, conventional=False):
    for name, xyz in GEOMETRIES.items():
        mol = molecule(f'* xyz 0 1\n{xyz}\n*', romelt_basis())
        mf = dft.RKS(mol, xc='pbe0')
        if gpu:
            mf = mf.to_gpu()
        mf.grids.level = 5
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
        if not mf.converged:
            raise ValueError(f'{name}: unconverged SCF')
        # Table I of Grimme (2013), entries 2 and 7. Table 2 of Bannwarth &
        # Grimme (2014), entries 1 and 5. P4 1T1 has three components.
        printed, count = (2.09, 1) if name == 'CH2S' else (5.31, 3)
        if conventional:
            td = tdscf.TDA(mf)
            td.nstates, td.conv_tol = count, 1.e-6
            td.kernel()
            if not all(td.converged) or len(td.e) != count:
                raise ValueError(f'{name}: unconverged TDA')
            yield _line(name, 'TDA', td.e*HARTREE2EV, 2.26 if name == 'CH2S' else 5.29)
            continue
        for tda, threshold in ((True, 8.), (False, 10.)):
            r = stda.analyze(mf, tda=tda, ethresh=threshold, mo_window=2.4*threshold,
                             nroots=count, multipoles=False)
            yield _line(name, 'sTDA' if tda else 'sTDDFT', r['energy_ev'], printed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--gpu', action='store_true')
    mode.add_argument('--conventional', action='store_true', help='run the CPU TDA control')
    for row in compare(**vars(parser.parse_args())):
        print(json.dumps(row, allow_nan=False), flush=True)
