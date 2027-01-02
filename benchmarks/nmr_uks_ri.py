"""Point-moment energy differences against the GPU UHF shielding class."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import nmr
from .ump2_ri_shielding import AUX, AXIS, NH2, ORIGIN, SPIN, energy, field


def check(only=False, *, step=.001, atom=0):
    from electrolites import fastdfj  # noqa: F401
    from electrolites.nmr_uks import NMR

    m = gto.M(atom=NH2, basis='sto-3g', unit='bohr', spin=1, verbose=0)
    mf = scf.UHF(m).density_fit(auxbasis='weigend', only_dfj=only)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    moment = field(mf, 'giao', AUX, 1, m.atom_coord(atom), ORIGIN, evaluate=energy)
    ref = (4*moment(step/2)-moment(step))[0]/3*nist.ALPHA**2*1.e6
    obj = NMR(mf.to_gpu())
    obj.shielding_nuc = [atom]
    actual = obj.kernel()[0]
    target = nmr.shielding(mf, [atom])['total'][0]
    return dict(only_dfj=only, step=step, atom=atom, reference=float(ref),
                energy_difference=float(abs(AXIS @ actual @ SPIN-ref)),
                cpu_difference=float(abs(actual-target).max()))


def diagnostic(xc=None, *, only=False):
    """Hold the orbitals fixed while varying explicit and induced interactions."""
    from unittest.mock import patch

    import cupy as cp
    from pyscf import dft
    from electrolites import fastdfj, xc_omega  # noqa: F401
    from electrolites.nmr_uks import NMR

    xc_omega.apply()
    m = gto.M(atom=NH2, basis='sto-3g', unit='bohr', spin=1, verbose=0)
    if xc is None:
        mf = scf.UHF(m)
    else:
        mf = dft.UKS(m, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    ref = nmr.shielding(mf)['total']
    gpu = mf.to_gpu()
    obj = NMR(gpu)
    fitted = obj.get_fock()
    direct = NMR(gpu.undo_df()).get_fock()
    dia = obj.dia()

    def error(source):
        tensor = nmr.PPM*(dia+obj.para(obj.solve_mo1(source)))
        return float(abs(tensor-ref).max())

    result = dict(xc=xc, only_dfj=only, source=float(cp.abs(fitted-direct).max()),
                  corrected=error(fitted), direct_source=error(direct))
    # Reproduce the old induced field with the installed GPU4PySCF.
    with patch.object(nmr, 'magnetic_kernel', lambda mf, tau: mf.gen_response(hermi=2)):
        result.update(native=error(fitted), original=error(direct))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--step', type=float, default=.001)
    cli.add_argument('--atom', type=int, default=0)
    cli.add_argument('--diagnostic', action='store_true')
    args = vars(cli.parse_args())
    if args.pop('diagnostic'):
        out = [diagnostic(xc, only=only) for xc in (None, 'pbe', 'camb3lyp')
               for only in (False, True)]
    else:
        out = check(**args)
    print(json.dumps(out, allow_nan=False))
