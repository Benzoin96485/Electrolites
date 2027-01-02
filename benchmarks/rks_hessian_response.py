"""Reproduce the GPU4PySCF RKS Hessian alias and test the local response.

Use an unpatched process to measure the native operator. This script never
patches GPU4PySCF or enables optional accelerators. All models are synthetic.
"""
import argparse
import json
from math import comb

import numpy as np
from pyscf import dft, gto, lib

from electrolites import pressure
from electrolites._population import host

WATER = 'O .1 .05 .02; H .14 .77 -.59; H -.12 -.75 -.6'


def build(mol, case, *, gpu, xc='tpss', fit=True, grid=None):
    mf = dft.RKS(mol, xc=xc)
    mf.grids.atom_grid, mf.grids.prune = (30, 110), None
    mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
    if grid is not None:
        mf.grids.coords, mf.grids.weights = grid.coords.copy(), grid.weights.copy()
    if case == 'pcm':
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.surface_discretization_method = 'ISWIG'
        mf.with_solvent.equilibrium_solvation = False
    if case == 'draco':
        from benchmarks.draco_hessian import EXAMPLE
        from electrolites import draco, moist
        mf = moist.attach(mf, radii=draco.Draco(EXAMPLE, acidity=.1),
                          cavity='ISWIG', point_potential=True, lebedev_order=23)
    elif case != 'vacuum':
        kwargs = {} if case == 'pcm' else dict(lebedev_order=11)
        mf = pressure.attach(mf, gostshyp=0. if case == 'pv' else 40., pv=6., **kwargs)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 1.e-9, 350
    mf.conv_tol_cpscf = 1.e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    return mf


def tensors(count):
    """Isolate overlapping output in both five-component contractions."""
    import cupy as cp
    from gpu4pyscf.hessian import rks

    rng = np.random.default_rng(215)
    data = {}
    for nc in (4, 5):
        for name, rows in (('response', 9), ('fixed_h1', 3)):
            f = rng.normal(size=(nc, nc, 4096))
            x = rng.normal(size=(rows, nc, 4096))
            ref = np.einsum('axg,xyg->ayg', x, f)
            scale = abs(ref).max()
            dev_f, original, expected = map(cp.asarray, (f, x, ref))
            dev_x = original

            def product(out):
                if name == 'response':
                    return rks.contract('axg,xyg->ayg', dev_x, dev_f, out=out)
                return rks.contract('xyg,sxg->syg', dev_f, dev_x, out=out)

            separate = abs(host(product(None))-ref).max()/scale
            # Start each call with a fresh device copy. Moving the array
            # to/from the host in the loop can hide the intermittent error.
            errors = []
            for _ in range(count):
                dev_x = original.copy()
                errors.append(abs(product(dev_x)-expected).max())
            errors = host(cp.stack(errors))/scale
            data[f'{name}_{nc}'] = dict(separate=float(separate), overlap=float(errors.max()),
                                        failures=int((errors > 1.e-12).sum()))
    return data


def products(mf, count):
    """Native gas reference, repeated MO response and fixed-grid H1."""
    import cupy as cp
    from gpu4pyscf.hessian import rks
    from pyscf.hessian.rhf import gen_vind
    from electrolites._mgga_h1 import make_h1
    from electrolites._pressure_response import rks_ao_response

    c, w = mf.mo_coeff, mf.mo_occ
    n = c.shape[1]*int((w > 0).sum())
    z = np.random.default_rng(17).normal(size=(9, n))
    batch = cp.asarray(z)
    cpu = mf.to_cpu()
    if getattr(cpu, 'with_df', None) is not None:
        # Do not reuse a GPU range-separated DF object with a different
        # auxiliary Mole on the CPU (PySCF checks both omega values).
        cpu.with_df.reset(cpu.mol)
    cpu.grids.coords = host(mf.grids.coords)
    cpu.grids.weights = host(mf.grids.weights)
    cpu.grids.non0tab = cpu.grids.screen_index = None
    cpu_c, cpu_w = host(c), host(w)
    cpu_ao = np.asarray(cpu.Hessian().make_h1(cpu_c, cpu_w))
    cpu_h1 = cpu_c.T @ cpu_ao @ cpu_c[:, cpu_w > 0]
    cpu_response = gen_vind(cpu, cpu_c, cpu_w)(z).reshape(z.shape)
    snapshot = rks.contract, rks.nr_rks_fxc_mo, rks._get_vxc_deriv1

    def repeat(operator, ref):
        first = host(operator()).reshape(ref.shape)
        drift = 0.
        worst = float(abs(first-ref).max())
        for _ in range(count-1):
            now = host(operator()).reshape(ref.shape)
            drift = max(drift, float(abs(now-first).max()))
            worst = max(worst, float(abs(now-ref).max()))
        return dict(drift=drift, vs_cpu=worst)

    h = mf.Hessian()
    h.grid_response = False
    with lib.temporary_env(mf, cphf_grids=mf.grids):
        native = h.gen_vind(c, w)
        out = dict(native=repeat(lambda: native(batch), cpu_response),
                   fixed_h1=repeat(lambda: h.make_h1(c, w), cpu_h1),
                   local_h1=repeat(lambda: make_h1(h, mf), cpu_h1))
        with lib.temporary_env(h, get_veff_resp_mo=rks_ao_response(mf)):
            local = h.gen_vind(c, w)
            out['local'] = repeat(lambda: local(batch), cpu_response)
            single = cp.concatenate([local(row[None]) for row in batch])
            out['batch'] = float(abs(local(batch)-single).max())
            out['scale'] = float(abs(local(batch)-local(batch*.001)*1000.).max())
    if snapshot != (rks.contract, rks.nr_rks_fxc_mo, rks._get_vxc_deriv1):
        raise AssertionError('the global RKS methods changed')
    return out


def probe(mol, case, *, fixed=False, step=None, order=None, **options):
    """Fresh CPU/GPU SCFs, repeated solves and independent energy/gradient differences."""
    from gpu4pyscf.hessian import rks

    if fixed and case == 'draco':
        raise ValueError('DRACO uses moving grids')
    cpu, dev = (build(mol, case, gpu=gpu, **options) for gpu in (False, True))
    ref, test = cpu.Hessian(), dev.Hessian()
    if fixed:
        ref.grid_response = test.grid_response = False

    def state():
        solvent = getattr(dev, 'with_solvent', None)
        return (rks.contract, rks.nr_rks_fxc_mo, rks._get_vxc_deriv1,
                dev.mo_coeff, dev.grids, dev.grids.coords, dev._numint,
                getattr(dev, 'cphf_grids', None), getattr(solvent, 'equilibrium_solvation', None))

    before = state()
    h = host(ref.kernel())
    a = host(test.kernel()).copy()
    b = host(test.kernel())
    if any(x is not y for x, y in zip(before, state())):
        raise AssertionError('leaked a backend method or changed the original SCF settings')
    result = dict(vs_cpu=float(abs(h-a).max()), repeat=float(abs(a-b).max()),
                  residual=test.response_residual, trace=float(np.einsum('aaxx->', a)))
    v = np.random.default_rng(314).normal(size=(mol.natm, 3))
    v /= np.linalg.norm(v)
    hv = np.einsum('abxy,by->ax', a, v)

    def value(offset):
        xyz = mol.atom_coords()+offset*v
        other = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        # Freeze both coordinates and weights for the fixed-grid control.
        # Use independent CPU densities on that exact grid.
        mf = build(other, case, gpu=not fixed, grid=cpu.grids if fixed else None, **options)
        grad = mf.nuc_grad_method()
        grad.grid_response = not fixed
        return np.r_[float(mf.energy_tot()), host(grad.kernel()).ravel()]

    # Fixed TPSS quadratures are particularly sensitive to atomic motion.
    if step is None:
        step = .000375 if fixed else .003
    if order is None:
        order = 10 if fixed else 4
    n = order//2
    k = np.arange(1, n+1)
    weights = np.array([(-1)**(i+1)*comb(2*n, n+i)/comb(2*n, n) for i in k])
    p, m = (np.array([value(sign*i*step) for i in k]) for sign in (1., -1.))
    center = value(0.)[0] if fixed else float(dev.energy_tot())
    en = (2.*weights/k**2) @ ((p[:, 0]-center)+(m[:, 0]-center))/step**2
    fd = (weights/k) @ (p-m)/step
    result.update(step=step, order=order)
    result.update(energy=float(abs((hv*v).sum()-en)),
                  gradient=float(abs(hv.ravel()-fd[1:]).max()))
    return result


def fixed_efg(mol, count, *, step=.00015, **options):
    """Propagate H1 through the EFG and contact-density solve on identical MOs."""
    from electrolites import _efg_hfc_grad, efg_hfc

    cpu = build(mol, 'vacuum', gpu=False, **options)
    device = cpu.to_gpu()

    def response(mf):
        return efg_hfc.gradients(mf, atoms=[0], grid_response=False, tol=1.e-11)[0]

    ref = response(cpu)
    direction = np.random.default_rng(319).normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)
    rows = {}
    for k in (-2, -1, 1, 2):
        xyz = mol.atom_coords()+step*k*direction
        other = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        moved = build(other, 'vacuum', gpu=False, grid=cpu.grids, **options)
        rows[k] = efg_hfc.efg(moved, atoms=[0])[0]

    def native(driver, mf):
        return driver.make_h1(mf.mo_coeff, mf.mo_occ)

    # Isolated benchmark only. Swap the Electrolites dispatcher temporarily
    # to reproduce the pre-repair result without modifying GPU4PySCF.
    with lib.temporary_env(_efg_hfc_grad, make_h1=native):
        old = [response(device) for _ in range(count)]
    new = [response(device) for _ in range(count)]
    out = {}
    for key in ('V', 'rho0'):
        name = 'd'+key
        def compare(results):
            return dict(vs_cpu=float(max(abs(z[name]-ref[name]).max() for z in results)),
                        drift=float(max(abs(z[name]-results[0][name]).max() for z in results)))

        diff = (8*(rows[1][key]-rows[-1][key])-(rows[2][key]-rows[-2][key]))/(12*step)
        exact = np.einsum('ax...,ax->...', new[0][name], direction)
        out[name] = dict(native=compare(old), local=compare(new),
                         finite_difference=float(np.max(np.abs(diff-exact))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=['tensors', 'vacuum', 'efg', 'pv', 'gost', 'pcm', 'draco'],
                        default='vacuum')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--xc', default='tpss')
    parser.add_argument('--direct', action='store_true')
    parser.add_argument('--fixed', action='store_true')
    parser.add_argument('--repeat', type=int, default=8)
    parser.add_argument('--order', type=int, choices=range(2, 13, 2))
    parser.add_argument('--step', type=float)
    args = parser.parse_args()
    if args.step is not None and (not np.isfinite(args.step) or args.step <= 0.):
        parser.error('use a positive step in bohr')
    if args.repeat < 2:
        parser.error('provide at least two repeats')
    if args.fixed and args.case in ('draco', 'vacuum', 'efg', 'tensors'):
        parser.error('--fixed applies to pressure cases only')
    mol = gto.M(atom=WATER, basis=args.basis, verbose=0)
    options = dict(xc=args.xc, fit=not args.direct)
    if args.case == 'tensors':
        out = tensors(args.repeat)
    elif args.case == 'efg':
        out = fixed_efg(mol, args.repeat, step=args.step or .00015, **options)
    elif args.case == 'vacuum':
        out = products(build(mol, 'vacuum', gpu=True, **options), args.repeat)
    else:
        out = probe(mol, args.case, fixed=args.fixed, order=args.order, step=args.step, **options)
    print(json.dumps(dict(settings=vars(args), results=out), indent=2))


if __name__ == '__main__':
    main()
