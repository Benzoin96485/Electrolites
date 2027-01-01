"""Open-shell CEH controls with local xTB, DRACO data, ORCA and optionally tblite.

Choose a new scratch folder with --orca or replay from the same folder
without --orca. --stencil adds displaced ORCA single points and compares
their first and second directional derivatives with the gradient and
Hessian. --provider native uses analytic CEH and orbital response.
External providers use numerical charge derivatives. No downloads.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from pyscf.data.elements import charge as nuclear_charge

from benchmarks import draco_compare, draco_orca
from electrolites import draco, draco_hessian
from electrolites._draco_external import _env, _xyz
from electrolites._population import host

_NH2 = draco_orca.MOLECULES['amino'][2]
_CH2 = _NH2.replace('N', 'C')
_WATER = draco_orca.MOLECULES['water'][2]
MOLECULES = {
    'nh2': (0, 2, _NH2), 'nh24': (0, 4, _NH2),
    'ch2': (0, 1, _CH2), 'ch23': (0, 3, _CH2),
    'water': (0, 1, _WATER), 'waterion': (1, 2, _WATER),
    'ch3iminus': (-1, 2, next(draco_orca.iodine_cases())[1]['atoms']),
    'no': (0, 2, 'N 0 0 .14; O .01 0 1.26'),
    'o2minus': (-1, 2, 'O 0 0 .14; O .01 0 1.48'),
    'cnminus': (-1, 3, 'C 0 0 .14; N .01 0 1.32'),
    'formaterad': (0, 2, draco_orca.MOLECULES['formate'][2]),
}


def cases():
    for folder, model, solvent in (('orca', 'cpcm', 'water'),
                                    ('orca_smd', 'smd', 'acetonitrile')):
        for name, (charge, mult, atoms) in MOLECULES.items():
            case = dict(name=name, charge=charge, mult=mult, atoms=atoms,
                        solvent=solvent, model=model, charges='ceh', tight=True)
            if name == 'ch3iminus':
                case['ecp'] = {'I': 'def2-svp'}
            yield f'{folder}/{name}', case


def _tblite(executable, z, x, charge, spin, temperature):
    """Unrounded, independent charge calculation with tblite 0.8.0."""
    with TemporaryDirectory(prefix='el-tblite-ceh-') as tmp:
        path = Path(tmp)
        (path/'solute.xyz').write_text(_xyz(z, x))
        command = [str(executable), 'guess', '--method', 'ceh', '--etemp-guess',
                   str(temperature), '--charge', str(charge), '--spin', str(abs(spin)),
                   '--json', 'ceh.json', 'solute.xyz']
        subprocess.run(command, cwd=path, env=_env(), stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=60, check=True)
        data = json.loads((path/'ceh.json').read_text())
    if data['version'] != '0.8.0':
        raise ValueError('this comparison uses tblite 0.8.0')
    q = np.asarray(data['charges'])
    if q.shape != z.shape or not np.isfinite(q).all() or abs(q.sum()-charge) > 1.e-8:
        raise ValueError('invalid tblite charges')
    return q


def _slope(e, k, step):
    """Fourth-order central directional derivative for scalars or arrays."""
    return (8.*(e[k]-e[-k])-e[2*k]+e[-2*k])/(12.*k*step)


def check_charge(mol, case, direction, settings, tblite=None, step=.002):
    """Compare pullbacks with fresh charges and radii at fixed spin."""
    provider = draco.Draco.from_archive(case['solvent'], case['model'], **settings)
    x = mol.atom_coords()
    z = np.array([nuclear_charge(e) for e in mol.elements])
    q, pull = provider.charges(z, x, mol.charge, spin=mol.spin)
    r, dr = provider(mol)
    result = dict(orca_q=float(abs(q-case['ceh']).max()), orca_r=float(abs(r-case['radii']).max()))
    if abs(mol.spin) > 1:
        low = provider.charges(z, x, mol.charge, spin=abs(mol.spin) % 2)[0]
        result['low_spin_change'] = float(abs(q-low).max())
    if tblite:
        for temperature in (4000, 5000):
            ref = _tblite(tblite, z, x, mol.charge, mol.spin, temperature)
            result[f'tblite_{temperature}'] = float(abs(ref-q).max())
    for label, fn, adjoint in (('q', provider.charges, pull), ('r', provider.evaluate, dr)):
        values = {}
        for k in (1, -1, 2, -2):
            y = x+k*step*direction
            if tblite and label == 'q':
                values[k] = _tblite(tblite, z, y, mol.charge, mol.spin, 4000)
            else:
                values[k] = fn(z, y, mol.charge, spin=mol.spin)[0]
        ref = _slope(values, 1, step)
        target = [(adjoint(v)*direction).sum() for v in np.eye(len(z))]
        result[label+'_slope'] = float(abs(ref-target).max())
    return result


def _occupied(path, mol, executable):
    """Read the local occupied space to initialize the SCF or check state identity."""
    from pyscf.tools import molden
    if executable:
        converter = executable.with_name('orca_2mkl')
        subprocess.run([str(converter), 'case', '-molden'], cwd=path, env=_env(),
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
    src, _, c, occ, *_ = molden.load(str(path/'case.molden.input'), verbose=0)
    c, occ = np.asarray(c), np.asarray(occ)
    # Here the def2-SVP functions go only through d. Verify the AO metric
    # and the electronic occupations even when an ECP is used on iodine.
    if (src.elements != mol.elements or abs(src.atom_coords()-mol.atom_coords()).max() > 1.e-6
            or c.shape != (2, mol.nao, mol.nao) or occ.shape != (2, mol.nao)
            or not np.isin(occ, [0., 1.]).all() or not np.array_equal(occ.sum(axis=1), mol.nelec)
            or not np.isfinite(c).all() or abs(c.transpose(0, 2, 1) @ mol.intor('int1e_ovlp')
                                                @ c-np.eye(mol.nao)).max() > 1.e-6):
        raise ValueError('unexpected orbital file or incompatible def2-SVP basis')
    return [a[:, w > 0.] for a, w in zip(c, occ)]


def _overlap(first, second, ovlp):
    return min(np.linalg.svd(c.T @ ovlp @ d, compute_uv=False).min()
               for c, d in zip(first, second) if c.shape[1])


def _solve(mol, case, gpu, dm, settings):
    mf = scf.HF(mol)
    if gpu:
        mf = mf.to_gpu()
        if dm is not None:
            import cupy
            dm = cupy.asarray(dm)
    mf = draco.attach(mf, case['solvent'], case['model'], eps=case['eps'], **settings,
                      width_table='jpcb2005', switch_cutoff=1.e-7)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-12, 1.e-7, 500
    precise = settings.get('tblite') or settings['charges'] == 'native-ceh'
    if gpu and (case.get('ecp') or precise):
        # Suppress incremental energy drift at the tighter threshold and
        # in the iodine ECP case. These controls fit a full Fock rebuild.
        mf.direct_scf = False
    if precise:
        mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-8
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def displaced(path, exe, mol, case, direction, occupied, moread, workers, step):
    """Generate or replay six independent ORCA single points at fixed spin."""
    def reference(k):
        y = (mol.atom_coords()+k*step*direction)*nist.BOHR
        xyz = '; '.join(f'{e} '+' '.join(f'{v:.15g}' for v in row)
                        for e, row in zip(mol.elements, y))
        folder = path/f'd{k:+d}'
        inp = draco_orca.deck(dict(case, atoms=xyz))
        if moread:
            inp = inp.replace('! HF', '! MOREAD HF').replace(
                '%maxcore', '%moinp "../case.gbw"\n%maxcore')
        if exe:
            draco_orca.run(exe, folder, inp)
        if (folder/'case.inp').read_text() != inp:
            raise ValueError(f'changed ORCA input in {folder}')
        row = draco_orca.parse(folder, case)
        if occupied is not None:
            other = mol.set_geom_(y, unit='Angstrom', inplace=False)
            second = _occupied(folder, other, exe)
            ovlp = gto.intor_cross('int1e_ovlp', mol, other)
            row['overlap'] = _overlap(occupied, second, ovlp)
        return row

    offsets = (-4, -2, -1, 1, 2, 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        states = dict(zip(offsets, pool.map(reference, offsets)))
    return states


def _stencil(path, exe, mf, case, direction, occupied, settings, args, step=.002):
    """Repeat every displacement in ORCA. Report changes to the active surface."""
    mol = mf.mol
    method = 'response' if args.provider == 'native' else 'gradient'
    result = draco_hessian.analyze(mf, method=method, step=args.outer_step, order=args.order,
                                   strict_surface=False)
    g, h = result['gradient'], result['hessian']
    slope = float(np.sum(g*direction))
    curvature = float(np.einsum('abxy,ax,by', h, direction, direction))

    states = displaced(path, exe, mol, case, direction, occupied, args.moread, args.workers, step)
    offsets = tuple(states)
    e = {k: v['energy']-case['energy'] for k, v in states.items()}
    out = dict(slope=slope, curvature=curvature, points=[s['points'] for s in states.values()],
               translation=result['translation'], asymmetry=result['asymmetry'])
    if method == 'response':
        out.update(stencil_evaluations=result['stencil_evaluations'],
                   response_residual=result['response_residual'])
    else:
        out.update(minimum_overlap=result['minimum_overlap'], switches=len(result['surface_changes']))
    if occupied is not None:
        out['orca_minimum_overlap'] = min(state['overlap'] for state in states.values())
        out['changed_state'] = [k for k, state in states.items() if state['overlap'] < .9]
        if out['changed_state']:
            # The points belong to different stationary solutions.
            return out

    def errors(energies):
        rows = {}
        for k in (2, 1):
            d2 = (16.*(energies[k]+energies[-k])-energies[2*k]-energies[-2*k])/(12.*(k*step)**2)
            rows[str(k*step)] = dict(gradient_error=slope-_slope(energies, k, step),
                                     curvature_error=curvature-d2)
        return rows

    out.update(errors(e))
    if args.provider in ('tblite', 'native'):
        # Remove the eight-decimal CEH charge files from the energy check.
        # Each point starts its own SCF, seeded at the central density.
        central = float(mf.energy_tot())
        fresh = {}
        for k in offsets:
            xyz = mol.atom_coords()+k*step*direction
            other = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            shifted = _solve(other, case, args.gpu, mf.make_rdm1(), settings)
            draco_hessian._overlap(mf, shifted)
            fresh[k] = float(shifted.energy_tot())-central
        out[args.provider+'_energies'] = errors(fresh)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--orca', type=Path, help='run local ORCA 7.0.0 in a fresh scratch tree')
    cli.add_argument('--tblite', type=Path, help='also compare with tblite 0.8.0 guess')
    cli.add_argument('--provider', choices=('xtb', 'tblite', 'native'), default='xtb')
    cli.add_argument('--inner-step', type=float, default=.0005, help='charge displacement in bohr')
    cli.add_argument('--outer-step', type=float, default=.002, help='gradient displacement in bohr')
    cli.add_argument('--order', type=int, choices=(2, 4), default=2, help='outer stencil order')
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--molden', action='store_true',
                     help='reconverge UHF starting at ORCA orbitals. Requires orca_2mkl '
                     'next to --orca or local case.molden.input files on replay')
    cli.add_argument('--select', choices=MOLECULES, nargs='+')
    cli.add_argument('--model', choices=('cpcm', 'smd'))
    cli.add_argument('--stencil', action='store_true')
    cli.add_argument('--moread', action='store_true',
                     help='use the central ORCA orbitals at displaced geometries')

    args = cli.parse_args()
    if args.moread and not args.stencil:
        cli.error('--moread requires --stencil')
    exe = args.orca.resolve() if args.orca else None
    tblite = args.tblite.resolve() if args.tblite else None
    if args.provider == 'tblite' and not tblite:
        cli.error('--provider tblite requires --tblite')
    settings = dict(charges='native-ceh' if args.provider == 'native' else 'ceh',
                    step=args.inner_step,
                    tblite=tblite if args.provider == 'tblite' else None)
    for name, definition in cases():
        if args.select and definition['name'] not in args.select:
            continue
        if args.model and definition['model'] != args.model:
            continue
        case = draco_orca.collect(args.folder, name, definition, exe)
        mol = draco_compare.molecule(case)
        d = np.random.default_rng(888).normal(size=(mol.natm, 3))
        d /= np.linalg.norm(d)
        result = check_charge(mol, case, d, settings, tblite)
        occupied = _occupied(args.folder/name, mol, exe) if args.molden and mol.spin else None
        dm = np.array([c @ c.T for c in occupied]) if occupied is not None else None
        mf = _solve(mol, case, args.gpu, dm, settings)
        if occupied is not None:
            final = [c[:, w > 0] for c, w in zip(host(mf.mo_coeff), host(mf.mo_occ))]
            result['guess_overlap'] = _overlap(occupied, final, mol.intor('int1e_ovlp'))
            if result['guess_overlap'] < .9:
                raise RuntimeError('the central UHF occupied space changed')
        data = draco_compare.values(mf)
        result.update(case=name, delta=draco_compare.compare(mol, case, data),
                      net=data['balance'], energy=data['energy'], molden=dm is not None,
                      provider=args.provider, gpu=args.gpu,
                      inner_step=None if args.provider == 'native' else args.inner_step)
        if args.stencil:
            result.update(outer_step=args.outer_step, order=args.order, moread=args.moread)
            result['stencil'] = _stencil(args.folder/name, exe, mf, case, d, occupied, settings, args)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
