"""Recompute the LED dispersion controls (energies in Eh, coordinates in bohr).

    python -m benchmarks.adld_did he2
    python -m benchmarks.adld_did --gpu
    python -m benchmarks.adld_did --generate /scratch/did --orca /path/to/orca
    python -m benchmarks.adld_did --gpu --raw /scratch/did

The first two commands use samples of the ORCA 7.0.0 cubes. --generate runs
ORCA and orca_plot and writes a reference file in a new directory. --raw
uses *all* points in those cubes. The unpaired argument names default to
all cases. Full host open-shell CC can be slow.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
from pyscf import dft

from electrolites import adld
from . import adld_did_orbitals as orbitals
from .hfld_led import two_fragment_input

DATA = Path(__file__).parent/'data/adld_did_orca7.json'


def _property(text, key):
    table = text.split('&'+key+' [')[1].splitlines()
    n = int(table[0].split('&Dim (')[1].split(',')[0])
    return np.array([row.split()[1:] for row in table[3:3+n]], dtype=float)


def _cube(path):
    with path.open() as fp:
        fp.readline()
        fp.readline()
        natm, *origin = fp.readline().split()
        axes = np.array([fp.readline().split() for _ in range(3)], dtype=float)
        for _ in range(int(natm)):
            fp.readline()
        values = np.fromstring(fp.read(), sep=' ')
    shape = axes[:, 0].astype(int)
    if np.prod(shape) != len(values) or not np.isfinite(values).all() or not values.any():
        raise ValueError(f'Invalid DID cube {path}')
    return dict(origin=np.array(origin, float).tolist(), shape=shape.tolist(),
                step=axes[:, 1:].tolist()), values


def _raw(name, root):
    job = root/name
    if 'TERMINATED NORMALLY' not in job.with_suffix('.out').read_text():
        raise ValueError(f'{name} failed')
    if f'ElDens File    ... {name}.ded21' not in job.with_suffix('.plot').read_text():
        raise ValueError(f'{name} missing ORCA DID record')
    text = job.with_suffix('.property.txt').read_text()
    d = dict(strong=float(_property(text, 'dispContr')[1, 0]),
             weak=float(_property(text, 'dispWeak')[1, 0]))
    for scheme in ('Mulliken', 'Loewdin'):
        for key in ('disp', 'corr'):
            d[key+'_'+scheme.lower()] = _property(text, 'ADLD'+key+'Atomic_'+scheme).ravel().tolist()
    return d, *_cube(job.with_suffix('.eldens.cube'))


def reference(name, root):
    """Keep a deterministic sample, stratified by squared-density mass."""
    d, cube, v = _raw(name, root)
    d['input'] = (root/f'{name}.inp').read_text()
    d['projection'] = orbitals.summary(root, name)
    cdf = np.cumsum(v*v)
    sample, counts = np.unique(np.searchsorted(cdf, (np.arange(64)+.5)/64*cdf[-1]),
                               return_counts=True)
    d['cube'] = dict(cube, index=sample.tolist(), counts=counts.tolist(), values=v[sample].tolist())
    if 'CCSD(T)' in d['input']:
        control = 'cc'+name[1:]
        ccsd, grid, z = _raw(control, root)
        if cube != grid:
            raise ValueError('nonmatching CCSD and CCSD(T) grid')
        d['ccsd'] = ccsd
        d['ccsd_did_max'] = float(np.max(abs(v - z)))
    return d


def generate(data, root, orca):
    """Run the serial two-fragment ORCA workflow in an empty scratch directory."""
    exe = Path(shutil.which(orca) or orca).resolve(strict=True)
    plot = exe.with_name('orca_plot')
    root.mkdir(parents=True, exist_ok=False)
    for name, case in data['cases'].items():
        inputs = {name: case['input']}
        if 'CCSD(T)' in case['input']:
            inputs['cc'+name[1:]] = case['input'].replace('CCSD(T)', 'CCSD')
        for tag, deck in inputs.items():
            (root/f'{tag}.inp').write_text(deck)
            with (root/f'{tag}.out').open('w') as stream:
                subprocess.run([exe, tag+'.inp'], cwd=root, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            with (root/f'{tag}.plot').open('w') as stream:
                subprocess.run([plot, tag+'.gbw', '-i'], cwd=root, stdout=stream,
                               input='1\n15\ny\n4\n60\n12\n13\n', text=True, timeout=120,
                               stderr=subprocess.STDOUT, check=True)
        orbitals.export(root, name, exe.with_name('orca_2json'))
        data['cases'][name] = reference(name, root)
    (root/DATA.name).write_text(json.dumps(data, indent=1)+'\n')


def beta_core_qro(mf):
    """Independent H2O.OH control. Only rotate the UHF-derived QRO DOMO block.

    Use the same occupied and virtual projectors. Diagonalizing beta instead
    of spin-average Fock inside the DOMOs changes which two orbitals freeze.
    Pass the resulting QRO determinant through the solver's spatial-orbital
    interface. This test does not solve an ROHF SCF.
    """
    from pyscf import scf
    from electrolites.dlpno.ref_uhf import qro
    c, nd, ns = qro(mf)
    fa, fb = mf.get_fock(dm=mf.make_rdm1())
    _, u = np.linalg.eigh(c[:, :nd].T @ fb @ c[:, :nd])
    c[:, :nd] = c[:, :nd] @ u
    obj = scf.addons.convert_to_rhf(mf)
    obj.mo_coeff = c
    obj.mo_occ = np.repeat([2., 1., 0.], [nd, ns, c.shape[1]-nd-ns])
    obj.mo_energy = np.diag(c.T @ (.5*(fa+fb)) @ c).copy()
    obj.mo_energy[:nd] = np.diag(c[:, :nd].T @ fb @ c[:, :nd])
    obj.e_tot = obj.energy_tot(dm=obj.make_rdm1())
    return obj


def host_solver(mf, **opts):
    """Host DOI, dipoles, local orbitals and amplitude iterations, with no CUDA dependency."""
    from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO, minimum_boys
    from electrolites.dlpno.setup import count_frozen_core
    opts['localizer'] = 'boys'
    if mf.mol.spin:
        ref = 'qro' if mf.mo_occ.ndim == 2 else 'rohf'
        return CPUUDLPNO(mf, reference=ref, ensure_minimum=True, **opts)
    ncore = count_frozen_core(mf.mol)
    active = mf.mo_coeff[:, ncore:mf.mol.nelec[0]]
    localized, _ = minimum_boys(mf.mol, active)
    return CPUDLPNO(mf, c_lmo=localized, **opts)


def host_hfld(mf, groups, opts, loc='boys_scdm'):
    from electrolites.dlpno import led
    s = host_solver(mf, fragments=groups, triples=None, **opts)
    s.fragment_plan.restrict_doubles(strong_model='pair_domain')
    s.kernel()
    if s.fragment_plan.weak_only:
        exc = led.Excitations({}, np.zeros(len(groups)), localizer=loc)
    else:
        with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
            dipoles = mf.mol.intor_symmetric('int1e_r', comp=3)
        exc = led._strong(s, dipoles, led_localizer=loc)
    return SimpleNamespace(solver=s, excitations=exc, weak=s.fragment_plan.weak_dispersion)


def driver(case, gpu=False, beta_core=False, *, qro_fock='average'):
    """Use the common SCF, occupation and basis controls of benchmarks.hfld_led."""
    from electrolites.dlpno import led
    if qro_fock not in ('average', 'spin_blocks') or (beta_core and qro_fock != 'average'):
        raise ValueError('use either the beta-core control or a supported QRO convention')
    deck = case['input']
    mf, groups, opts = two_fragment_input('DID', deck)
    if mf.mol.spin and not beta_core:
        opts['qro_fock'] = qro_fock
    loc = 'boys_scdm'
    if 'HFLD' in deck:
        if not gpu:
            return host_hfld(mf, groups, opts, loc)
        from electrolites.hfld import HFLD
        d = HFLD(mf, groups, led_localizer=loc, strong_model='pair_domain',
                 uhf_stability=None, **opts)
        d.kernel()
        return d
    for key in ('ORCA_COMPAT', 'MIN_PNOS'):
        opts.pop(key)
    if 'TCutPairs 0' not in deck:
        opts.pop('T_CUT_PAIRS')
    opts.update(fragments=groups, pno='tight', triples='t0' if 'CCSD(T)' in deck else None)
    if beta_core and mf.mol.spin:
        # Supply the prescribed spatial orbitals only to the CC solver.
        # Use the converged UHF (and the solver's C_ref) in the LED checks.
        led._validate(mf)
        if gpu:
            from electrolites.dlpno.uhf import UDLPNO as solver
            s = solver(beta_core_qro(mf), reference='rohf', **opts)
        else:
            s = host_solver(beta_core_qro(mf), **opts)
    elif gpu:
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        d = DLPNO_CCSD_T(mf, led=True, led_localizer=loc, **opts)
        d.kernel()
        return d
    else:
        s = host_solver(mf, **opts)
    s.fragment_plan.led_requested = True
    s.kernel()
    if beta_core and mf.mol.spin:
        s.mf = mf
    return SimpleNamespace(solver=s, led=led.decompose(s, led_localizer=loc))


def points(cube):
    index = np.asarray(cube['index']) if 'index' in cube else np.arange(np.prod(cube['shape']))
    ijk = np.array(np.unravel_index(index, cube['shape'])).T
    return cube['origin'] + ijk @ cube['step']


def relative_error(cube, value, ref):
    """Full relative L2 or its squared-density-weighted quantile estimate."""
    if 'counts' in cube:
        # Drawing in proportion to ref**2 estimates sum(error**2)/sum(ref**2)
        # by the mean *pointwise relative* squared error. Do not weight twice.
        return float(np.sqrt(np.average(((value-ref)/ref)**2, weights=cube['counts'])))
    return float(np.linalg.norm(value-ref)/np.linalg.norm(ref))


def compare(name, case, *, gpu=False, raw=None, beta_core=False, qro_fock='average'):
    """Report signed energy shifts and relative L2 errors for alternative density models."""
    d = driver(case, gpu, beta_core, qro_fock=qro_fock)
    s, mol = d.solver, d.solver.mol
    if raw is None:
        cube = case['cube']
        y = np.array(cube['values'])
    else:
        case = reference(name, raw)
        cube, y = _cube(raw/f'{name}.eldens.cube')
    x = points(cube)
    a = adld.local(d, weak=False)
    b = adld.local(d)
    row = dict(system=name, gpu=gpu, points=len(y), beta_core=beta_core,
               qro_fock=qro_fock if mol.spin and not beta_core else None,
               strong=a.energy, weak=b.details['weak'],
               delta_strong=a.energy-case['strong'], delta_weak=b.details['weak']-case['weak'])
    for scheme in ('mulliken', 'loewdin'):
        t = 'scaled' if 'ccsd' in case else None
        part = adld.local(d, population=scheme, weak=False, triples=t)
        row['delta_'+scheme] = float(np.max(abs(part.atoms-case['disp_'+scheme])))
        if t:
            cc = case['ccsd']
            prediction = (np.array(cc['disp_'+scheme])*case['corr_'+scheme]/cc['corr_'+scheme])
            row['orca_ratio_'+scheme] = float(np.max(abs(prediction-case['disp_'+scheme])))
            row['orca_did_change'] = case['ccsd_did_max']
    g = dft.gen_grid.Grids(mol)
    g.level = 3
    g.build()
    for key, data, weak in (('strong', a, False), ('all', b, True)):
        v = adld.interaction_density(d, g.coords, weak=weak)
        row['quadrature_'+key] = float(v @ g.weights - data.energy)
    did = adld.interaction_density(d, x, weak=False)
    if gpu:
        import cupy
        device = adld.interaction_density(d, cupy.asarray(x), weak=False)
        row['cpu_gpu_max'] = float(np.max(abs(did-device.get())))
    # Fit the independent cube to LMO densities and check the occupation
    # convention. Normalized spatial orbitals already have unit norm.
    c = s.orb.C_lmo
    z = (mol.eval_gto('GTOval', x) @ c)**2
    e = a.details['orbital_energies']
    np.testing.assert_allclose(did, z @ e, atol=1e-12, rtol=0)
    if raw is not None:
        row.update(orbitals.diagnose(raw, name, s, e, cube, y))
    occ = np.where(np.arange(s.n) < getattr(s, 'nda', s.n), 2., 1.)
    fitted = np.linalg.lstsq(z, y, rcond=None)[0]
    row['fitted_sum'] = float(fitted.sum())
    for key, pred in (('strong', did), ('all', z @ b.details['orbital_energies']),
                      ('divide_occ', z @ (e/occ)), ('half_somo', z @ (e*occ/2)),
                      ('fit', z @ fitted)):
        row['relative_'+key] = relative_error(cube, pred, y)
    return row


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('cases', nargs='*')
    args.add_argument('--gpu', action='store_true')
    qro = args.add_mutually_exclusive_group()
    qro.add_argument('--beta-core', action='store_true',
                     help='independently test beta-Fock DOMOs for open-shell CC')
    qro.add_argument('--qro-fock', choices=('average', 'spin_blocks'), default='average',
                     help='actual open-shell solver setting for CC and HFLD')
    args.add_argument('--raw', type=Path)
    args.add_argument('--generate', type=Path)
    args.add_argument('--orca', default='orca')
    ns = args.parse_args()
    data = json.loads(DATA.read_text())
    data['cases'] = {k: data['cases'][k] for k in ns.cases or data['cases']}
    if ns.generate:
        generate(data, ns.generate, ns.orca)
        return
    for name, case in data['cases'].items():
        row = compare(name, case, gpu=ns.gpu, raw=ns.raw,
                      beta_core=ns.beta_core, qro_fock=ns.qro_fock)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
