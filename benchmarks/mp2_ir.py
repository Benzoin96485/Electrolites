"""Energy, density-moment and field-gradient checks of MP2 atomic polar tensors."""
import argparse
import json

import numpy as np
from pyscf import mp, scf
from pyscf.mp.dfmp2_native import SCSDFRMP2

from electrolites import mp2_density_motion as md
from electrolites import mp2_ir
from electrolites._mp2_raman import Static, _fit
from electrolites._mp2_vcd import _rotate
from electrolites._nuclear_response import _origin

from .mp2_density_motion import _weights
from .mp2_density_motion_orca import FIELD
from .mp2_ri_motion import _diff, direction, maximum, molecule, solve
from .mp2_ri_raman_orca import MODELS


def by_field(mf, frozen, auxbasis, c_os, c_ss, *, bare_exact=False):
    """Differentiate the analytic gradient via a field response of the pair density."""
    m = mf.mol
    with _origin(m):
        if bare_exact:
            from .mp2_ri_gradient_orca import _BareExactK
            fit = _BareExactK(mf, auxbasis, True)
        else:
            fit = _fit(mf, auxbasis, True)
        r = Static(mf, frozen, False, True, interactions=fit, c_os=c_os, c_ss=c_ss)
        apt = m.atom_charges()[:, None, None]*np.eye(3)
        for j, op in enumerate(r.dip):
            x = r.first(op)
            # The Raman algorithm splits the rotation between two orders.
            # A first derivative needs the full transport of the pair density.
            gamma = x.gamma-.5*_rotate(r.gamma, x.z)
            apt[:, :, j] += r._forces(x.d, gamma, [(r.dv[:, j], r.full)])
        return apt


def check(model, label='water', frozen=1, *, gpu=False, step=.003, field=.0015):
    method, auxbasis, os, ss = MODELS[model]
    opts = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    m = molecule(label)
    mf = solve(m, method=method)
    v = direction(m)
    x = mf.to_gpu() if gpu else mf
    a = mp2_ir.tensors(x, **opts)
    full = np.einsum('ax,axy->y', v, a['apt'])
    corr = np.einsum('ax,axy->y', v, a['apt_corr'])

    def displaced(t):
        mol = m.set_geom_(m.atom_coords()+t*v, unit='Bohr', inplace=False)
        h = scf.hf.get_hcore(mol)
        r = np.einsum('x,xij->ij', FIELD, mol.intor('int1e_r', 3))
        nuclear = mol.atom_charges() @ mol.atom_coords() @ FIELD

        def perturbed(q):
            y = solve(mol, method=method, seed=mf.make_rdm1(), hcore=h+q*r)
            if auxbasis is None:
                pt = mp.MP2(y, frozen=frozen).run()
                ec = os*pt.e_corr_os+ss*pt.e_corr_ss
            else:
                with SCSDFRMP2(y, ps=os, pt=ss, auxbasis=auxbasis, frozen=frozen) as pt:
                    ec = pt.kernel()
            return y.e_tot-q*nuclear+ec, ec

        # The low-gap LiH example needs a higher-order field stencil.
        values = np.array([perturbed(k*field) for k in (-3, -2, -1, 1, 2, 3)])
        w = np.delete(_weights(3, 1), 3)
        return w @ (values-values[0])/field

    de, dc = _diff(displaced, step)

    def moment(correlation_only):
        response = md.nuclear(mf, v, correlation_only=correlation_only, **opts)
        return np.array([response.project([0.], axis=e).dipole[0] for e in np.eye(3)])

    return dict(model=model, label=label, frozen=frozen, gpu=gpu, step=step, field=field,
                energy=float(abs(full @ FIELD+de)), energy_corr=float(abs(corr @ FIELD+dc)),
                moment=maximum(full-moment(False)), moment_corr=maximum(corr-moment(True)),
                gradient=maximum(a['apt']-by_field(mf, **opts)),
                translation=a['translation_error'], rotation=a['rotation_error'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, gpu=args.gpu), allow_nan=False))
