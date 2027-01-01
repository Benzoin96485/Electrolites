"""Check neutral COSMO-RS derivatives with independent liquid and SCF calculations."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import dft, gto
from pyscf.data.nist import BOHR

from electrolites import cosmors as rs, cosmors_geometry as geo
if __package__:
    from .cosmors_orca import orca_pair, python_system, replay
else:
    from cosmors_orca import orca_pair, python_system, replay


def _same_cells(m, other):
    return (np.array_equal(m.atom, other.atom)
            and np.array_equal(m._cells(.001)[1], other._cells(.001)[1]))


def _maximum(x):
    x = np.asarray(x)
    if not np.isfinite(x).all():
        raise FloatingPointError('nonfinite comparison')
    return float(np.max(abs(x)))


def _rewrite(path, dest, m):
    """Vary only surface fields in a temporary copy for opencosmorspy."""
    lines = path.read_text().splitlines()
    start = next(i for i, v in enumerate(lines) if 'G_width' in v)+1
    charges = lines.index('C-PCM corrected charges:')+1
    for i, v in enumerate(lines[:start]):
        if '# Volume' in v:
            lines[i] = f'{m.volume/BOHR**3:.16f}  # Volume'
        elif '# Area' in v:
            lines[i] = f'{m.area.sum()/BOHR**2:.16f}  # Area'
    for i, (x, area, q) in enumerate(zip(m.coords, m.area, m.charge)):
        values = [f'{v:.16f}' for v in (*x/BOHR, area/BOHR**2)]
        lines[start+i] = ' '.join(values+lines[start+i].split()[4:])
        lines[charges+i] = f'{q:.16f}'
    dest.write_text('\n'.join(lines)+'\n')


def _reference(files, gas, jobs):
    # Same Table 1 parameters as the preceding audit plus the surface
    # terms in kcal/mol/Å² for the separate free energy comparison.
    system = python_system([])
    system.par.dgsolv_tau = {rs.nuclear_charge(k): v/4.184
                             for k, v in rs.PARAMETERS['tau'].items()}
    system.par.dgsolv_eta = -18.61/4.184
    for path, e in zip(files, gas):
        system.add_molecule([str(path)], e_gas=e, n_ring_atoms=0)
    for x, t, ref in jobs:
        system.add_job(np.array([x, 1.-x]), t, 'pure_component' if ref == 'pure' else 'cosmo')
    system.add_job(np.array([0., 1.]), rs.T0, 'solvation_energy')
    out = system.calculate()
    return np.r_[out['tot']['lng'][:-1].ravel(), 4.184*out['dGsolv'][-1, 0]]


def _perturb(m, field, vector, h):
    args = {k: getattr(m, k) for k in ('coords', 'area', 'volume', 'charge')}
    args[field] = args[field]+h*vector
    return rs.Segments(**args, atom=m.atom, z=m.z, e_diel=m.e_diel, rings=m.rings,
                       parameters=m.parameters, e_conductor=m.e_conductor)


def _directions(m):
    i, k = np.argsort(-m.area, kind='stable')[:2]
    transfer = np.zeros_like(m.area)
    transfer[i], transfer[k] = 1., -1.
    shift = np.zeros_like(m.coords)
    shift[i, 0] = 1.
    return dict(charge=transfer, area=transfer, coords=shift, volume=1.)


def _regular(m, field, direction, h):
    for _ in range(20):
        moved = [_perturb(m, field, direction, h*v) for v in (1., -1., .5, -.5)]
        if all(_same_cells(m, candidate) for candidate in moved):
            return moved, h
        h *= .5
    raise ValueError('no displacement within a cell')


def native(folder, orca, gpu=False):
    """Compare integrated derivatives with ORCA's openCOSMORS executable.

    Small finite differences amplify rounding in the energy. Also report
    the discrepancy in the *change* between endpoints, before division.
    """
    deck = json.loads((folder/'run_opencosmors.json').read_text())
    files = [folder/Path(f).name for f in deck['componentPaths']]
    pair = orca_pair(files, deck['dGsolv_E_gas'][0])
    if (len(pair) != 2 or sorted(pair[1].z) != [1, 1, 8]
            or deck['dGsolv_numberOfAtomsInRing'] != [0, 0]):
        raise ValueError('use two components with water solvent and zero ring counts')
    backend = 'gpu' if gpu else 'cpu'
    center = geo.gsolv_derivatives(*pair, backend=backend)
    raw = json.loads((folder/'run_opencosmors_out.json').read_text())['dGsolv'][0][0][0]
    original = replay(orca, files, deck)
    if abs(raw-original) > 1.e-5:
        raise ValueError('input deck did not reproduce the stored native energy')
    yield dict(case=folder.name, native=4.184*original, dgsolv=center['dgsolv'],
               error=center['dgsolv']-4.184*original)
    start = dict(charge=.0002, area=.02, coords=.1, volume=.2)
    with TemporaryDirectory() as temp:
        for j, m in enumerate(pair):
            for field, direction in _directions(m).items():
                changed, h = _regular(m, field, direction, start[field])

                def slope(out):
                    return np.ravel(out['derivatives'][j][field]) @ np.ravel(direction)

                values, slopes, own = [], [], []
                for move in changed:
                    paths, placed = files.copy(), pair.copy()
                    placed[j] = move
                    paths[j] = Path(temp)/files[j].name
                    _rewrite(files[j], paths[j], move)
                    values.append(4.184*replay(orca, paths, deck))
                    result = geo.gsolv_derivatives(*placed, backend=backend)
                    own.append(result['dgsolv'])
                    slopes.append(slope(result))
                # Two-panel Simpson integration on [-h, h]. Nodes in
                # changed are +h, -h, +h/2, -h/2, respectively.
                integral = h*(slopes[0]+slopes[1]+4.*(slopes[2]+slopes[3])+2.*slope(center))/6.
                change = values[0]-values[1]
                yield dict(case=folder.name, species=j, field=field, h=h,
                           endpoints=values, analytic=slope(center), native_slope=change/(2.*h),
                           native_half=(values[2]-values[3])/h, change=change,
                           integrated=integral, native_error=integral-change,
                           internal_error=integral-(own[0]-own[1]),
                           endpoint_error=_maximum(np.subtract(own, values)))


def external(folder, gpu=False):
    """Compare analytical derivatives with value stencils of a second implementation."""
    deck = json.loads((folder/'run_opencosmors.json').read_text())
    files = [folder/Path(f).name for f in deck['componentPaths']]
    gas = deck['dGsolv_E_gas']
    pair = [rs.read_orcacosmo(path, gas_energy=e, rings=0, volume_origin='file')
            for path, e in zip(files, gas)]
    if sorted(pair[1].z) != [1, 1, 8]:
        raise ValueError('use a water solvent to match the independent volume convention')
    jobs = [(x, t, ref) for x in (0., .3, 1.) for t in (298.15, 350.)
            for ref in ('pure', 'conductor')]
    backend = 'gpu' if gpu else 'cpu'
    activities = [geo.activity_derivatives(pair, [x, 1.-x], t, reference=ref, backend=backend)
                  for x, t, ref in jobs]
    solvation = geo.gsolv_derivatives(*pair, molar_volume=18.06863632, backend=backend)
    values = np.r_[np.array([a['ln_gamma'] for a in activities]).ravel(), solvation['dgsolv']]
    other = _reference(files, gas, jobs)
    yield dict(case=folder.name, ln_gamma=_maximum(values[:-1]-other[:-1]),
               dgsolv=_maximum(values[-1]-other[-1]))
    with TemporaryDirectory() as temp:
        for j, m in enumerate(pair):
            start = dict(charge=1.e-6, area=1.e-4, coords=1.e-3, volume=.01)
            for field, direction in _directions(m).items():
                def slope(a):
                    g = np.asarray(a['derivatives'][j][field])
                    return g.reshape(-1, np.size(direction)) @ np.ravel(direction)
                target = np.concatenate([slope(a) for a in [*activities, solvation]])
                displaced, h = _regular(m, field, direction, start[field])
                value = []
                for idx, candidate in enumerate(displaced):
                    paths = files.copy()
                    paths[j] = Path(temp)/f'{j}_{field}_{idx}.orcacosmo'
                    _rewrite(files[j], paths[j], candidate)
                    value.append(_reference(paths, gas, jobs))
                for scale, (p, n) in zip((1., .5), (value[:2], value[2:])):
                    error = (p-n)/(2.*h*scale)-target
                    yield dict(case=folder.name, species=j, field=field, h=h*scale,
                               ln_gamma=_maximum(error[:-1]), dgsolv=_maximum(error[-1]),
                               magnitude=_maximum(target))


def _gas(atoms, basis, gpu, conv_tol_grad, offset=0.):
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    xyz = mol.atom_coords()
    xyz[1, 1] += offset
    mol.set_geom_(xyz, unit='Bohr')
    mf = dft.RKS(mol, xc=rs.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.atom_grid, mf.grids.prune = (50, 194), None
    mf.small_rho_cutoff = 0.
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, conv_tol_grad, 250
    return mf


def _orbital(m):
    """Largest final orbital gradient norm over the gas and conductor runs."""
    norms = []
    for label in ('gas', 'conductor'):
        mf = m.scf[label]
        g = mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock())
        norms.append(float((g.conj()*g).real.sum())**.5)
    return max(norms)


def electronic(basis, gpu, conv_tol_grad=1.e-9):
    """Independently rebuild both phases for each displacement."""
    atoms = ['F 0 .11 0; H -.1 -.05 .92', 'O 0 0 .13; H .18 .78 -.46; H .1 -.75 -.43']
    responses = [geo.segment_response(_gas(a, basis, gpu, conv_tol_grad)) for a in atoms]
    ms = [r['segments'] for r in responses]
    backend = 'gpu' if gpu else 'cpu'
    x = [.3, .7]
    a = geo.activity_geometry(responses, x, backend=backend)
    g = geo.gsolv_geometry(*responses, backend=backend)
    for j, (species, r) in enumerate(zip(atoms, responses)):
        yield dict(basis=basis, gpu=gpu, species=j, segments=len(ms[j].area),
                   conv_tol_grad=conv_tol_grad, orbital=_orbital(ms[j]),
                   cphf=r['response_residual'], adjoint=a['adjoint_residual'],
                   grid_margin=a['margins'][j]['bin'], area_margin=r['margins']['anchor'],
                   neutral=_maximum(r['derivatives']['charge'].sum(axis=2)))
        step, accepted = .0001, 0
        for _ in range(10):
            other = [rs.segments(_gas(species, basis, gpu, conv_tol_grad, u*step))
                     for u in (1., -1.)]
            if not all(_same_cells(ms[j], m) for m in other):
                step *= .5
                continue
            pairs = [ms[:j]+[m]+ms[j+1:] for m in other]
            p, n = [rs.ln_gamma(pair, x) for pair in pairs]
            out = dict(ln_gamma=_maximum((p-n)/(2.*step)-a['gradient'][j][:, 1, 1]))
            p, n = [rs.gsolv(*pair) for pair in pairs]
            for key, value in dict(g['term_gradients'], dgsolv=g['gradient']).items():
                out[key] = _maximum((p[key]-n[key])/(2.*step)-value[j][1, 1])
            for key, v in r['derivatives'].items():
                diff = (getattr(other[0], key)-getattr(other[1], key))/(2.*step)
                out['segment_'+key] = _maximum(diff-v[1, 1])
            yield dict(basis=basis, gpu=gpu, species=j, step=step,
                       orbital=max(_orbital(m) for m in other), errors=out)
            accepted += 1
            if accepted == 2:
                break
            step *= .5
        else:
            raise ValueError('no regular displacement for this grid')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--basis', default=rs.BASIS)
    parser.add_argument('--conv-tol-grad', type=float, default=1.e-9,
                        help='SCF orbital gradient tolerance for the electronic benchmark')
    parser.add_argument('--orca-files', type=Path, nargs='+', help='Instead, replay these '
                        'ORCA 7 solute-in-water jobs with opencosmorspy 1.0.0.')
    parser.add_argument('--orca', type=Path, help='Use openCOSMORS in this ORCA directory '
                        'instead of opencosmorspy for the file checks.')
    args = parser.parse_args()
    if not np.isfinite(args.conv_tol_grad) or args.conv_tol_grad <= 0.:
        parser.error('--conv-tol-grad must be positive and finite')
    if args.orca and not args.orca_files:
        parser.error('--orca needs --orca-files')
    if args.orca_files:
        jobs = [native(folder, args.orca.resolve(), args.gpu) if args.orca
                else external(folder, args.gpu) for folder in args.orca_files]
    else:
        jobs = [electronic(args.basis, args.gpu, args.conv_tol_grad)]
    for job in jobs:
        for row in job:
            print(json.dumps(row), flush=True)
