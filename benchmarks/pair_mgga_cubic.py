"""One-orbital static third derivatives and unrestricted open-shell controls."""
import argparse
import json

import numpy as np
from pyscf import dft, gto

from electrolites import _equilibrium_hessian as eq
from electrolites import _vcd, scf_raman
from electrolites._polar_response import susceptibility
from electrolites._raman import _polish, reference
from . import two_electron_tpss as pair
from .efg_hfc_grad import TightDIIS
from .raman_pcm import DIRECTION
from .raman_point import _first
from .scf_raman import displaced
from .vcd_ri_scf import _molecule

AXIS = np.array([.31, -.22, .19])


def _aligned(mf):
    """Ordinary meta-GGA f_xc with a matching virtual Fock block, no k_xc."""
    obj = reference(mf, ground_state=True)
    bare = eq.bare(obj)
    pcm = (obj, None) if getattr(obj, 'with_solvent', None) is not None else None
    _vcd._pair_virtuals(bare, obj._numint._xc_type(obj.xc), np, pcm)
    obj.mo_coeff, obj.mo_energy = bare.mo_coeff, bare.mo_energy
    return obj


def _alpha(mf):
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    return susceptibility(_aligned(mf), r, np, 1.e-11, 100)[0]


def unreduced(mf):
    """Replay the raw spin-adapted and raw spin-zero kernels on a private copy."""
    from copy import copy
    from electrolites import _moist_raman
    from electrolites._polar_response import static_response

    if mf.mol.nelectron != 2 or mf._numint._xc_type(mf.xc) != 'MGGA':
        raise ValueError('the raw-kernel diagnostic requires a two-electron meta-GGA')
    obj = _aligned(mf)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    field = static_response(obj, r, np, 1.e-10, 80)

    def project():
        result = _moist_raman.calculate(obj, field, None, 1.e-10, 80, 1024)
        return np.einsum('ax,axij->ij', DIRECTION, result['derivative'])

    raw = project()
    base = obj._numint.eval_xc_eff

    def evaluate(xc_code, rho, deriv=1, *, spin=None, **kwargs):
        if not spin:
            return base(xc_code, rho, deriv=deriv, spin=spin, **kwargs)
        d = np.asarray(rho).sum(axis=0)
        vals = list(base(xc_code, d, deriv=deriv, spin=0, **kwargs))
        n = d.shape[-1]
        for order in range(1, deriv+1):
            v = vals[order].reshape((1, 5)*order+(n,))
            vals[order] = np.broadcast_to(v, (2, 5)*order+(n,))
        return vals

    obj._numint = copy(obj._numint)
    obj._numint.eval_xc_eff = evaluate
    return raw, project()


def electric(mf, h, *, polish=False):
    """Differentiate independent zero- and first-order electric properties."""
    hcore, dm = mf.get_hcore(), mf.make_rdm1()
    r = mf.mol.intor_symmetric('int1e_r', comp=3)

    def dipole(obj):
        d = obj.make_rdm1()
        return -np.einsum('xij,ij->x', r, d if d.ndim == 2 else d.sum(0))

    def observe(t):
        obj = reference(mf, ground_state=True)
        core = hcore+t*np.einsum('x,xij->ij', AXIS, r)
        obj.get_hcore = lambda *args, **kw: core
        if polish:
            obj.conv_tol_grad = 1.e-10
        obj.kernel(dm0=dm)
        if not obj.converged:
            raise RuntimeError('unconverged finite-field control')
        if polish:
            _polish(obj, np, core, obj.get_ovlp(), 1.e-12)
            obj.e_tot = obj.energy_tot(dm=obj.make_rdm1())
        return dipole(obj), _alpha(obj) @ AXIS

    values = {t: observe(t) for t in (h, -h, .5*h, -.5*h)}
    a = _first(lambda t: values[t][0], h)
    b = _first(lambda t: values[t][1], h)
    x, y, u, v = (values[t][0] for t in (h, -h, .5*h, -.5*h))
    if polish:
        central = reference(mf, ground_state=True)
        _polish(central, np, hcore, central.get_ovlp(), 1.e-12)
        mu = dipole(central)
    else:
        mu = dipole(mf)
    finite = (16*(u+v-2*mu)-(x+y-2*mu))/(3*h*h)
    return a, b, finite


def check(name, *, gpu=False, field=None, h=.001, diagnostic=False):
    """Compare independent field and geometry derivatives of alpha to analytic tensors."""
    cpu = pair.solve(name)
    if gpu:
        import cupy as cp
        obj = pair.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    else:
        obj = cpu
    data = scf_raman.raman_response(obj)
    a, b, finite = electric(cpu, h)
    beta = np.einsum('ijk,j,k->i', data['hyperpolarizability'], AXIS, AXIS)

    def solve(m, seed):
        return pair.solve(name, mol=m, seed=seed)

    if field is None:
        mol = cpu.mol

        def alpha(t):
            m = mol.set_geom_(mol.atom_coords()+t*DIRECTION, unit='Bohr', inplace=False)
            return _alpha(solve(m, cpu.make_rdm1()))

        target = _first(alpha, h)
    else:
        target = displaced(cpu, solve, h=h, field=field)
    proj = np.einsum('ax,axij->ij', DIRECTION, data['derivative'])
    extra = {}
    if diagnostic:
        raw, spin_zero = unreduced(cpu)
        extra.update(raw_spin=float(abs(raw-target).max()),
                     raw_charge=float(abs(spin_zero-target).max()))
    return dict(name=name, gpu=gpu, h=h, field=field, scale=float(abs(target).max()),
                derivative=float(abs(proj-target).max()),
                polarizability=float(abs(data['polarizability'] @ AXIS-a).max()),
                beta=float(abs(beta-b).max()), beta_finite=float(abs(beta-finite).max()),
                beta_symmetry=data['beta_symmetry'], translation=data['translation'], **extra)


def unrestricted(name, xc='tpssh', *, gpu=False):
    """Test UKS with a paired state, an unpaired spin and a many-electron reference."""
    if name == 'nh2':
        mol = _molecule(name)
    elif name == 'na3':
        mol = gto.M(atom='Na .14 -.19 .11; H -.3 .12 2; H .4 -.2 2.1', spin=1,
                    basis={'Na': 'lanl2dz', 'default': '6-31g'}, ecp={'Na': 'lanl2dz'}, verbose=0)
    else:
        mol = gto.M(atom='H .14 -.19 .11; H -.3 .12 2; H .4 -.2 2.1', basis='6-31g',
                    spin=int(name == 'h3'), charge=int(name == 'pair'), verbose=0)
    obj = dft.UKS(mol, xc=xc)
    obj.grids.atom_grid, obj.grids.prune = (25, 74), None
    obj.small_rho_cutoff = 0.
    if gpu:
        obj = obj.to_gpu()
    else:
        obj.DIIS = TightDIIS
    obj.chkfile = None
    obj.run(conv_tol=1.e-12, conv_tol_grad=1.e-9 if gpu else 1.e-12,
            conv_check=gpu, max_cycle=120)
    if not obj.converged:
        raise RuntimeError('UKS control did not converge')
    return obj


def open_shell(name, h):
    mf = unrestricted(name)
    data = scf_raman.raman_response(mf)
    alpha = data['polarizability'] @ AXIS
    beta = np.einsum('ijk,j,k->i', data['hyperpolarizability'], AXIS, AXIS)
    a, b, finite = electric(mf, h, polish=True)
    return dict(name=name, h=h, nelec=mf.mol.nelec, scale=float(abs(beta).max()),
                polarizability=float(abs(alpha-a).max()), beta=float(abs(beta-b).max()),
                beta_finite=float(abs(beta-finite).max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cases', nargs='+')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--diagnostic', action='store_true', help='replay raw RKS meta-GGA kernels')
    cli.add_argument('--h', type=float, default=.001)
    cli.add_argument('--field', type=float, help='12 finite fields at each displaced geometry')
    cli.add_argument('--open', action='store_true', help='use UKS controls h3, nh2 or na3')
    args = cli.parse_args()
    if args.open and (args.gpu or args.field is not None or args.diagnostic):
        cli.error('the open-shell control accepts only --h')
    for key in args.cases:
        if args.open and key not in ('na3', 'nh2', 'h3'):
            cli.error('choose na3, nh2 or h3 with --open')
        if args.open:
            row = open_shell(key, args.h)
        else:
            row = check(key, gpu=args.gpu, field=args.field, h=args.h, diagnostic=args.diagnostic)
        print(json.dumps(row, allow_nan=False), flush=True)
