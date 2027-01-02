"""Moving versus fixed KS-3c Hessians on the same level-1 atomic grid.

    python -m benchmarks.composite_3c_hessian
    python -m benchmarks.composite_3c_hessian --run DIR --cases water_b3lyp nh2_pbeh
    python -m benchmarks.composite_3c_hessian --run DIR --gpu
    python -m benchmarks.composite_3c_hessian --collect DIR --data OUTPUT.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.ecp_grid_response import CASES as HEAVY
from electrolites import _draco_response, composite_3c_hessian as hess
from electrolites._equilibrium_hessian import _dipole, _overlap
from electrolites._population import host
from electrolites.composite_3c import _CompositeHess, _FittedShortRange, composite

DATA = Path(__file__).with_name('data')/'composite_3c_hessian.json'
MOLECULES = dict(HEAVY, water=('O 0 0 0; H 0 .757 .587; H 0 -.757 .6', 0),
                 nh2=('N 0 0 0; H 0 .8 .6; H 0 -.8 .63', 1))
CASES = {name+'_'+method.split('-')[0].lower(): (name, method, False)
         for name in ('water', 'nh2') for method in ('PBEh-3c', 'B3LYP-3c', 'HSE-3c')}
CASES.update(csf_hse=('csf', 'HSE-3c', False), sbh2_b3lyp=('sbh2', 'B3LYP-3c', False),
             agh_pbeh=('agh', 'PBEh-3c', False), water_hse_df=('water', 'HSE-3c', True),
             nh2_b3lyp_df=('nh2', 'B3LYP-3c', True), agh_pbeh_df=('agh', 'PBEh-3c', True),
             nh2_hse_df=('nh2', 'HSE-3c', True))
FROZEN = ('water_b3lyp', 'nh2_pbeh', 'csf_hse')


def solve(name, method, fit=False, *, gpu=False, coords=None, dm=None, fixed=None, level=1,
          auxbasis=None, tol=None):
    atom, spin = MOLECULES[name]
    mol = gto.M(atom=atom, basis={'default': [[0, [1., 1.]]]}, spin=spin, verbose=0)
    if coords is not None:
        mol.set_geom_(coords, unit='Bohr')
    mf = composite(mol, method, gpu=gpu, density_fit=fit, auxbasis=auxbasis)
    mf.conv_tol, mf.conv_tol_grad = (1.e-12, 2.e-8) if gpu else (1.e-13, 1.e-9)
    if tol is not None:
        mf.conv_tol_grad = tol
    mf.conv_tol_cpscf = 1.e-10
    if isinstance(level, tuple):
        mf.grids.atom_grid, mf.grids.prune = level, None
    else:
        mf.grids.level = level
    mf.small_rho_cutoff = 0.
    if fixed is not None:
        mf.grids.coords = fixed.coords.copy()
        mf.grids.weights = fixed.weights.copy()
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'{name} {method} SCF failed')
    return mf


def differentiate(mf, case, direction, step=.002, *, frozen=False):
    """Two fourth-order stencils for a normalized mixed Cartesian displacement."""
    coords = mf.mol.atom_coords()
    dm = mf.make_rdm1()
    e, g, mu = {0: float(mf.e_tot)}, {}, {}
    overlap = 1.
    for k in (-4, -2, -1, 1, 2, 4):
        other = solve(*case, coords=coords+direction*k*step/2, dm=dm,
                      fixed=mf.grids if frozen else None)
        overlap = min(overlap, _overlap(mf, other))
        driver = other.nuc_grad_method()
        driver.grid_response = not frozen
        g[k] = host(driver.kernel())
        e[k] = float(other.e_tot)
        mu[k] = _dipole(other)
    probes = []
    for m in (2, 1):
        h = m*step/2

        def first(v):
            return (8*(v[m]-v[-m])-(v[2*m]-v[-2*m]))/(12*h)

        second = (16*(e[m]+e[-m]-2*e[0])-(e[2*m]+e[-2*m]-2*e[0]))/(12*h*h)
        probes.append(dict(step=h, gradient=first(g).tolist(), energy=second, dipole=first(mu).tolist()))
    return dict(probes=probes, overlap=overlap)


def project(h, direction):
    return np.einsum('ax,abxy->by', direction, h)


def _full_minus_lr_hessian(trial):
    # The backend Hessian already fits the full and LR terms. Bypass
    # only the short-range adaptation on the private driver.
    inner = trial._derivative('Hessian', _CompositeHess)
    raw = super(_FittedShortRange, inner)
    inner.make_h1, inner.partial_hess_elec = raw.make_h1, raw.partial_hess_elec
    return _draco_response.coupled(trial, None, 1.e-9, 80, 0., inner=inner,
                                   label='separate fits')


def fit_control(small):
    """Stress the short-range identity with a deliberately undersized auxiliary basis."""
    aux = {'default': [[0, [2., 1.]], [0, [.3, 1.]], [1, [.6, 1.]]]} if small else None
    case = CASES['water_hse_df']
    mf = solve(*case, auxbasis=aux, tol=1.e-10)
    h, apt, _ = _full_minus_lr_hessian(mf)
    r = hess.analyze(mf)
    v = np.random.default_rng(41).normal(size=(mf.mol.natm, 3))
    v /= np.linalg.norm(v)
    g, p = [], []
    for k in (1, -1, 2, -2):
        other = solve(*case, coords=mf.mol.atom_coords()+.002*k*v, dm=mf.make_rdm1(),
                      auxbasis=aux, tol=1.e-10)
        _overlap(mf, other)
        g.append(other.nuc_grad_method().kernel())
        p.append(_dipole(other))
    scale = np.array([8., -8., -1., 1.])/.024
    dg, dp = np.einsum('i,iay->ay', scale, g), scale@p

    def deviation(mat, tensor):
        return dict(gradient=float(abs(project(mat, v)-dg).max()),
                    dipole=float(abs(np.einsum('ax,axy->y', v, tensor)-dp).max()))
    return dict(backend=deviation(h, apt), short=deviation(r['hessian'], r['dipole_derivative']))


def split_reference(mf):
    """CPU control matching GPU4PySCF's separate full and long-range fits."""
    if mf.method_3c != 'HSE-3c' or getattr(mf, 'with_df', None) is None:
        raise ValueError('requires a fitted CPU HSE-3c reference')
    trial = mf.copy()
    trial.scf_summary = {}
    trial.chkfile = None
    original = trial.get_k

    def get_k(mol=None, dm=None, hermi=1, omega=None):
        if omega is None or omega >= 0:
            return original(mol, dm, hermi, omega)
        return original(mol, dm, hermi)-original(mol, dm, hermi, -omega)

    dm = mf.make_rdm1()
    delta = get_k(dm=dm, omega=-.11)-original(dm=dm, omega=-.11)
    offset = -.42*(.25 if dm.ndim == 2 else .5)*np.sum(dm*delta)
    trial.get_k = get_k
    trial.kernel(dm0=dm)
    if not trial.converged:
        raise RuntimeError('full minus long-range SCF failed')
    return trial, float(offset)


def separate_fits(mf):
    """CPU moving Hessian with separate full and long-range exchange fits."""
    trial, offset = split_reference(mf)
    h, apt, residual = _full_minus_lr_hessian(trial)
    return dict(hessian=h, dipole=apt, energy=trial.e_tot, offset=offset,
                response=residual)


def grid_control():
    """Angular sensitivity of one linear ECP molecule at fixed geometry."""
    for level in (1, (80, 302), (100, 434)):
        mf = solve(*CASES['csf_hse'], level=level)
        r = hess.vibrational(mf)
        print(level, r['rotation'], r['translation'], r['modes']['frequency'].tolist(), flush=True)


def measure(key, gpu=False):
    case = CASES[key]
    mf = solve(*case)
    response = hess.analyze(mf)
    h, apt = response['hessian'], response['dipole_derivative']
    if gpu:
        device = solve(*case, gpu=True)
        driver = device.Hessian().set(grid_response=True)
        device_h = driver.kernel()
        def errors_against(reference, force, dipole):
            return dict(energy=float(device.e_tot-reference),
                        hessian=float(abs(force-device_h).max()),
                        dipole=float(abs(dipole-driver.dipole_derivative).max()))

        gpu_row = errors_against(mf.e_tot, h, apt)
        gpu_row['response'] = driver.response_residual
        if case[1] == 'HSE-3c' and case[2]:
            control = separate_fits(mf)
            gpu_row.update(offset=control['offset'],
                           matched=errors_against(control['energy'], control['hessian'],
                                                  control['dipole']))
        return gpu_row
    fixed = mf.Hessian().kernel()
    v = np.random.default_rng(41).normal(size=(mf.mol.natm, 3))
    v /= np.linalg.norm(v)
    row = dict(case=case, direction=v.tolist(), energy=mf.e_tot,
               hessian=project(h, v).tolist(), fixed=project(fixed, v).tolist(),
               dipole=np.einsum('ax,axy->y', v, apt).tolist(),
               response=response['response_residual'], translation=response['translation'],
               dipole_translation=response['dipole_translation'], rotation=response['rotation'],
               fixed_translation=float(abs(fixed.sum(axis=0)).max()),
               moving=differentiate(mf, case, v))
    if key in FROZEN:
        # A fixed-space atom-centred quadrature can converge much more
        # slowly in step size near a nucleus. Use a tighter step here.
        row['frozen'] = differentiate(mf, case, v, step=.0005, frozen=True)
    return row


def errors(row):
    h, v, fixed = (np.asarray(row[k]) for k in ('hessian', 'direction', 'fixed'))
    for j, probe in enumerate(row['moving']['probes']):
        out = dict(step=probe['step'], gradient=float(abs(h-probe['gradient']).max()),
                   energy=abs(float((h*v).sum())-probe['energy']),
                   dipole=float(abs(np.asarray(row['dipole'])-probe['dipole']).max()),
                   fixed=float(abs(fixed-probe['gradient']).max()))
        if 'frozen' in row:
            test = row['frozen']['probes'][j]
            out.update(step_fixed=test['step'], frozen=float(abs(fixed-test['gradient']).max()))
        yield out


def collect(directory):
    rows = {}
    for key, case in CASES.items():
        item = rows[key] = json.loads((directory/(key+'.json')).read_text())
        if tuple(item['case']) != case:
            raise ValueError(f'wrong case at {key}')
        device = directory/(key+'_gpu.json')
        if device.exists():
            item['gpu'] = json.loads(device.read_text())
    return dict(units='Eh, bohr, e', level=1, rows=rows)


def report(data):
    print('case                  h       G error      E error      µ error      fixed-G    frozen-G')
    for key, row in data['rows'].items():
        for r in errors(row):
            frozen = f"{r['frozen']:11.2e}" if 'frozen' in r else '         --'
            print(f"{key:18s} {r['step']:6.4f} {r['gradient']:12.2e} {r['energy']:12.2e}"
                  f" {r['dipole']:12.2e} {r['fixed']:12.2e} {frozen}")


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--grid-control', action='store_true')
    source.add_argument('--fit-control', action='store_true')
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--cases', nargs='+', choices=tuple(CASES))
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    if opts.grid_control:
        grid_control()
    elif opts.fit_control:
        for small in (False, True):
            print('reduced' if small else 'default', fit_control(small), flush=True)
    elif opts.run:
        opts.run.mkdir(parents=True, exist_ok=True)
        for key in opts.cases or CASES:
            row = measure(key, opts.gpu)
            print(key, row if opts.gpu else list(errors(row)), flush=True)
            target = opts.run/(key+('_gpu.json' if opts.gpu else '.json'))
            target.write_text(json.dumps(row, indent=1, allow_nan=False)+'\n')
    else:
        if opts.collect:
            opts.data.write_text(json.dumps(collect(opts.collect), indent=1, allow_nan=False)+'\n')
        report(json.loads(opts.data.read_text()))
