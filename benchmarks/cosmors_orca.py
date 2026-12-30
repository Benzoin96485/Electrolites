"""Run or replay independent openCOSMO-RS comparisons (see docs/M6_COSMORS.md)."""
import argparse
import json
import subprocess
from copy import copy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import dft, gto
from pyscf.data.nist import BOHR
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import erf, softmax

from electrolites import _cosmors_surface, cosmors

DATA = Path(__file__).parent/'data'/'cosmors_orca7.json'
SHIFT = np.array([8., 6., -4.])


def cases():
    """The ten stored inputs, all remaining fitted elements, OH and translations."""
    data = json.loads(DATA.read_text())['cases']
    out = {key.replace(' ', '-'): (v['solute'], v['solvent'], 1) for key, v in data.items()}
    water = data['methanol in water']['solvent']
    for name, xyz in {
        'oh': 'O 0 0 0; H 0 .05 .97',
        'phosphine': 'P 0 0 0; H 1.4 0 0; H -.12 1.4 0; H -.12 -.08 1.4',
        'silane': 'Si 0 0 0; H .85 .85 .85; H .85 -.85 -.85; H -.85 .85 -.85; H -.85 -.85 .85',
        'fluoromethane': 'C 0 0 0; F 1.37 0 0; H -.37 1.03 0; H -.37 -.515 .891; H -.37 -.515 -.891',
        'mebr': data['iodomethane in water']['solute'].replace('I ', 'Br '),
    }.items():
        out[name] = (xyz, water, 2 if name == 'oh' else 1)
    for name in ('acetone', 'methanol'):
        atoms = data[name+' in water']['solute'].split('; ')
        moved = []
        for atom in atoms:
            z, *coords = atom.split()
            moved.append(' '.join([z]+[f'{float(v)+s:.6f}' for v, s in zip(coords, SHIFT)]))
        out[name+'-shift'] = ('; '.join(moved), water, 1)
    return out


def generate(orca, directory, solute, solvent, multiplicity):
    """Only perform a native calculation in a new directory."""
    directory.mkdir(parents=True)
    xyz = solvent.split('; ')
    (directory/'solv.cosmorsxyz').write_text(f'{len(xyz)}\n0 1\n'+'\n'.join(xyz)+'\n')
    inp = ('%cosmors\n solventfilename "solv"\n sigmaprofile true\nend\n'
           f'* xyz 0 {multiplicity}\n'+solute.replace('; ', '\n')+'\n*\n')
    (directory/'run.inp').write_text(inp)
    with (directory/'run.out').open('w') as f:
        subprocess.run([orca/'orca', 'run.inp'], cwd=directory, check=True, stdout=f,
                       stderr=subprocess.STDOUT)


def python_system(paths, *, contacts=False):
    """opencosmorspy 1.0.0 with explicit published parameters (optional)."""
    from opencosmorspy import COSMORS
    from opencosmorspy.parameterization import openCOSMORS24a

    # Explicitly set the published precision and the Gerlach HB donor and
    # acceptor lists on the independent implementation.
    par = openCOSMORS24a()
    par.differentiate_hydrogens = False
    par.hb_don_elmnt_nr_arr = np.array([1])
    par.hb_acc_elmnt_nr_arr = np.array([6, 7, 8, 9, 15, 16, 17, 35, 53])
    par.cosmospace_conv_thresh = 1e-12
    par.a_eff, par.mf_alpha, par.hb_c = 5.925, 7281e3, 43327e3
    par.hb_sigma_thresh, par.comb_sg_a_std = .00961, 41.624
    par.calculate_contact_statistics_molecule_properties = contacts
    system = COSMORS(par)
    for path in paths:
        system.add_molecule([str(path)])
    return system


def python_reference(paths):
    """Numerical control with the public API of opencosmorspy 1.0.0 (optional)."""
    system = python_system(paths)
    pair = [cosmors.read_orcacosmo(path, volume_origin='file') for path in paths]
    refs = {'pure': 'pure_component', 'conductor': 'cosmo'}
    jobs = list(product([273.15, 298.15, 350., 400.], [0., .1, .5, .9, 1.], refs))
    for temperature, x, ref in jobs:
        system.add_job(np.array([x, 1.-x]), temperature, refs[ref])
    result = system.calculate()
    residual = []
    total = []
    for temperature, x, ref in jobs:
        for dest, comb in ((residual, False), (total, True)):
            dest.append(cosmors.ln_gamma(pair, [x, 1.-x], temperature, reference=ref,
                                         combinatorial=comb))
    return {'max_residual': np.max(abs(result['enth']['lng']-residual)),
            'max_comb': np.max(abs(result['comb']['lng']-(np.array(total)-residual))),
            'max_total': np.max(abs(result['tot']['lng']-total)),
            'sample': result['tot']['lng'][12].tolist()}


def orca_pair(paths, gas, settings='orca7'):
    return [cosmors.read_orcacosmo(path, gas_energy=e, rings=0, parameters=settings,
                                   volume_origin='file') for path, e in zip(paths, [gas, None])]


def replay(orca, paths, deck, *, substitute_volume=None, **overrides):
    with TemporaryDirectory() as tmpdir:
        cwd = Path(tmpdir)
        for i, src in enumerate(paths):
            raw = src.read_text()
            if i == 0 and substitute_volume is not None:
                old = next(s for s in raw.splitlines() if '# Volume' in s)
                new = next(s for s in substitute_volume.read_text().splitlines() if '# Volume' in s)
                raw = raw.replace(old, new)
            (cwd/src.name).write_text(raw)
        job = dict(deck, **overrides, componentPaths=[s.name for s in paths])
        (cwd/'job.json').write_text(json.dumps(job))
        subprocess.run([orca/'openCOSMORS', 'job.json', 'answer.json'], cwd=cwd,
                       stdout=subprocess.DEVNULL, check=True)
        return json.loads((cwd/'answer.json').read_text())['dGsolv'][0][0][0]


class _Reversed(cosmors.Segments):
    def types(self, step=.001):
        (s, o, donor, accept), a = super().types(step)
        return (s, s-.816*(o+.816*s), donor, accept), a


def alternatives(paths, gas, f):
    """Compare two possible orders, each grid, and the sign of the exponent."""
    settings = dict(cosmors.ORCA7, f_corr=f)
    result = {}
    for name in ('standard', 'perp_bin', 'reverse', 'positive'):
        if name == 'perp_bin':
            pair = orca_pair(paths, gas, dict(settings, grid='orthogonal'))
        else:
            pair = orca_pair(paths, gas, settings)
        for m in pair:
            if name == 'reverse':
                m.__class__ = _Reversed
            if name == 'positive':
                r2 = m.area/np.pi
                for attr, rad in [('sigma', .5), ('surroundings', 1.)]:
                    z = r2+rad**2
                    log_w = cdist(m.coords, m.coords, 'sqeuclidean')/z+np.log(r2*rad**2/z)
                    setattr(m, attr, softmax(log_w, axis=1) @ (m.charge/m.area))
        result[name] = cosmors.gsolv(*pair)['dgsolv_kcal']
    return result


def operator_check(path):
    """Reconstruct the unconstrained and constrained conductor from printed potentials."""
    _, points, normals, charges, volume, _ = _cosmors_surface.read(path)
    coords, area = points[:, :3], points[:, 3]
    v, q, switch, width = points[:, [4, 5, 7, 8]].T
    r = cdist(coords, coords)
    np.fill_diagonal(r, 1.)
    both = 1./np.sqrt((1./width**2)[:, None]+1./width**2)
    matrix = erf(both*r)/r
    np.fill_diagonal(matrix, np.sqrt(2./np.pi)*width/switch)
    u = np.linalg.solve(matrix, np.ones(len(q)))
    projected = q-u*(q.sum()/u.sum())
    return {'max_potential_Eh': np.max(abs(matrix @ q+v)),
            'max_charge_e': np.max(abs(projected-charges)), 'raw_charge_e': q.sum(),
            'constant_potential_spread': np.ptp(matrix @ charges+v), 'volume_bohr3': volume,
            'shifted_prediction_bohr3': np.sum(area[:, None]*(coords+SHIFT/BOHR)*normals)/3.}


def calculated(xyz, mult, gpu):
    ecp = {'I': cosmors.BASIS} if 'I ' in xyz else {}
    mol = gto.M(atom=xyz, basis=cosmors.BASIS, ecp=ecp, spin=mult-1, verbose=0)
    cls = dft.UKS if mol.spin else dft.RKS
    mf = cls(mol, xc=cosmors.XC).density_fit(auxbasis='def2-universal-jfit')
    mf.grids.level, mf.conv_tol, mf.max_cycle = 4, 1e-10, 100
    if gpu:
        mf = mf.to_gpu()
    return cosmors.segments(mf, parameters='orca7', volume_origin='zero', rings=0)


def compare(scf, fixed, gpu):
    """Isolate electronic and geometric contributions on the same mesh."""
    error = {}
    centered = [copy(m) for m in scf]
    for key, a, b in zip(['solute', 'solvent'], centered, fixed):
        dist, order = cKDTree(b.coords).query(a.coords)
        if (len(order) != len(b.area) or len(np.unique(order)) != len(order)
                or dist.max() > 2e-6 or not np.array_equal(a.atom, b.atom[order])):
            raise RuntimeError(f'different {key} meshes')
        error[key] = {'max_displacement_A': dist.max(),
                      'max_charge_e': np.max(abs(a.charge-b.charge[order])),
                      'max_area_A2': np.max(abs(a.area-b.area[order]))}
        a.volume = a.scf['conductor'].with_solvent._host.volume()*BOHR**3
    a, b = (cosmors.gsolv(*pair) for pair in (scf, fixed))
    for term in ('dielectric', 'residual', 'combinatorial', 'surface', 'volume'):
        error[term] = (a[term]-b[term])/4.184
    out = {'scf': a['dgsolv_kcal'], 'centered': cosmors.gsolv(*centered)['dgsolv_kcal'],
           'differences': error}
    if gpu:
        out['gpu_solver_error'] = cosmors.gsolv(*scf, backend='gpu')['dgsolv_kcal']-out['scf']
    return out


def precision(directory, orca, policy):
    """Control the electronic error using ORCA's own generated BP86 input."""
    paths = []
    for job in ('solute_vac', 'solute_cpcm', 'solvent_cpcm'):
        name = 'run.'+job
        base = directory/('control-'+policy.replace(' ', '-'))
        base.mkdir(exist_ok=True)
        # Never mix old orbital restart files into the precision control.
        with TemporaryDirectory(dir=base) as tmpdir:
            work = Path(tmpdir)
            deck = (directory/(name+'.inp')).read_text()
            (work/'single.inp').write_text(f'! {policy}\n'+deck)
            log = base/(name+'.out')
            with log.open('w') as output:
                subprocess.run([orca/'orca', 'single.inp'], cwd=work, check=True, stdout=output,
                               stderr=subprocess.STDOUT)
            text = log.read_text()
            energy = float(text.split('FINAL SINGLE POINT ENERGY')[-1].split()[0])
            if job == 'solute_vac':
                gas = energy
                continue
            mol = job.split('_')[0]
            path = base/('run.'+mol+'.orcacosmo')
            header = (directory/path.name).read_text().split('\n#COSMO\n')[0]
            original = header.split('FINAL SINGLE POINT ENERGY')[1].split()[0]
            path.write_text(header.replace(original, str(energy))+'\n#COSMO\n'
                            +(work/'single.cpcm').read_text()+'\n#COSMO_corrected\n'
                            +(work/'single.cpcm_corr').read_text())
            paths.append(path)
    return orca_pair(paths, gas)


def main(args):
    root = args.directory.resolve()
    orca = args.orca.resolve() if args.orca else None
    if args.precision and not (args.scf and orca):
        raise ValueError('precision controls require --orca and --scf')
    data = cases()
    chosen = list(data) if not args.cases else args.cases
    for key in chosen:
        if key not in data:
            raise ValueError(f'choose one of {list(data)}')
        if not (root/key).is_dir():
            if orca is None:
                raise ValueError('set --orca to generate missing calculations')
            generate(orca, root/key, *data[key])
    cache = {}
    for key in chosen:
        d = root/key
        deck = json.loads((d/'run_opencosmors.json').read_text())
        gas = deck['dGsolv_E_gas'][0]
        paths = [d/'run.solute.orcacosmo', d/'run.solvent.orcacosmo']
        pair = orca_pair(paths, gas)
        ref = json.loads((d/'run_opencosmors_out.json').read_text())['dGsolv'][0][0][0]
        out = {'case': key, 'orca': ref, 'fixed': cosmors.gsolv(*pair)['dgsolv_kcal'],
               'operator': operator_check(paths[0])}
        published = [cosmors.read_orcacosmo(path, gas_energy=e)
                     for path, e in zip(paths, [gas, None])]
        out['ring_atoms'] = published[0].rings
        out['qspr'] = published[1].molar_volume()
        if 53 not in published[0].z:
            out['published'] = cosmors.gsolv(*published)['dgsolv_kcal']
        out['fixed_using_qspr'] = cosmors.gsolv(*pair, molar_volume=out['qspr'])['dgsolv_kcal']
        if args.python_reference:
            out['activities'] = python_reference(paths)
        if args.scf:
            solute, solvent, mult = data[key]
            gpu = args.scf == 'gpu'
            if solvent not in cache:
                cache[solvent] = calculated(solvent, 1, gpu)
            scf = [calculated(solute, mult, gpu), cache[solvent]]
            out.update(compare(scf, pair, gpu))
            if args.precision:
                for policy in ('VeryTightSCF', 'DEFGRID3', 'VeryTightSCF DEFGRID3'):
                    rerun = precision(d, orca, policy)
                    out[policy] = compare(scf, rerun, gpu)['differences']
                    out[policy]['fixed'] = cosmors.gsolv(*rerun)['dgsolv_kcal']
        if orca and key in ('acetone-in-water', 'methanol-in-water', 'benzene-in-benzene',
                            'mebr', 'iodomethane-in-water'):
            for f in (2.4, 0., 1.2):
                out[f'fCorr={f}'] = dict(alternatives(paths, gas, f),
                                         orca=replay(orca, paths, deck, fCorr=f))
            moved = root/(key.split('-')[0]+'-shift')/'run.solute.orcacosmo'
            if moved.exists():
                out['volume_only'] = replay(orca, paths, deck, substitute_volume=moved)
        if orca and key in ('benzene-in-benzene', 'tetrahydrofuran-in-water'):
            rings = 6 if key.startswith('benzene') else 5
            out['ring_only'] = replay(orca, paths, deck, dGsolv_numberOfAtomsInRing=[rings, 0])
        print(json.dumps(out, default=float), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='scratch for ORCA case folders')
    parser.add_argument('cases', nargs='*', help='e.g. acetone-in-water acetone-shift')
    parser.add_argument('--orca', type=Path, help='directory with orca and openCOSMORS')
    parser.add_argument('--precision', action='store_true', help='rerun ORCA with --scf')
    parser.add_argument('--python-reference', action='store_true', help='requires opencosmorspy 1.0.0')
    parser.add_argument('--scf', choices=('cpu', 'gpu'), help='recompute gas and conductor')
    main(parser.parse_args())
