"""Indirect spin-spin couplings from independent field-dependent MP2 energies."""
import argparse
import json

import numpy as np
from pyscf import gto
from pyscf.data import nist

from electrolites import mp2_ssc, nmr
from .mp2_magnetizability import energy, fitted, ri, system
from .nmr import WATER
from .mp2_rotation import SPIN, AXIS, MODELS

UNIT = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
UNIT *= 1.e-19/nist.NUC_MAGNETON**2


def _integrals(mf, auxbasis):
    m = mf.mol
    fit = getattr(mf, 'with_df', None)
    if fit is None or mf.only_dfj or auxbasis is None:
        exact = m.intor('int2e')
    j = fitted(m, fit.auxbasis) if fit is not None else exact
    k = j if fit is not None and not mf.only_dfj else exact
    g = fitted(m, auxbasis) if auxbasis else exact
    return mf.get_hcore(), mf.get_ovlp(), j, k, g


def orbital(mf, integrals, frozen, step):
    m = mf.mol
    a, b = m.atom_coords()[:2]

    def perturb(coord, axis):
        with m.with_rinv_origin(coord):
            op = m.intor_asymmetric('int1e_prinvxp', 3)
        return -1j*np.einsum('x,xij->ij', axis, op)

    ha, hb = perturb(a, SPIN), perturb(b, AXIS)
    # Form the dot product of the two vector potentials explicitly.
    ua = np.cross(SPIN, np.eye(3))
    ub = np.cross(AXIS, np.eye(3))
    mixed = np.einsum('xi,yi,xyab->ab', ua, ub, nmr.dso_integral(m, a, b, 110))

    return orbital_slopes(mf, integrals, frozen, step, ha, hb, mixed)


def orbital_slopes(mf, integrals, frozen, step, ha, hb, mixed):
    """Reoptimize complex orbitals in the two vector potentials."""
    h, *rest = integrals

    def slope(op, ds):
        return (energy(mf, h+op, *rest, frozen)-energy(mf, h-op, *rest, frozen))/(2*ds)

    def curve(ds):
        # Complex conjugation takes one pair of increments into its negative.
        plus = energy(mf, h+ds*(ha+hb), *rest, frozen)
        minus = energy(mf, h+ds*(ha-hb), *rest, frozen)
        return np.array([slope(ds*mixed, ds), (plus-minus)/(2*ds*ds)])

    return dict(zip(('dso', 'pso'), (4*curve(.5*step)-curve(step))/3, strict=True))


def check(model='scs', label='water', frozen=1, *, step=.0015, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    m = (gto.M(atom=WATER, basis='def2-svp', unit='Bohr', verbose=0)
         if label == 'native' else system(label))
    mf = ri.solve(m, method=method)
    options = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    x = mp2_ssc.kernel(mf.to_gpu() if gpu else mf, [(0, 1)], **options)
    integrals = _integrals(mf, auxbasis)
    numerical = orbital(mf, integrals, frozen, step)
    out = dict(model=model, label=label, frozen=frozen, gpu=gpu, step=step)
    for term, values in numerical.items():
        for key, raw in [('scf', values[0]), ('corr', os*values[1]+ss*values[2])]:
            got = x[key]['K'][term][0]
            out[term+'_'+key] = float(abs(SPIN @ got @ AXIS-UNIT*raw))
            if key == 'corr':
                out[term+'_correction'] = float(UNIT*raw)
                out[term+'_transposed'] = float(abs(AXIS @ got @ SPIN-UNIT*raw))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, gpu=args.gpu), allow_nan=False))
