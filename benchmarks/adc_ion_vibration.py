"""Independent controls for removal, addition and CVS-IP vibrational bands.

    python -m benchmarks.adc_ion_vibration --cpu-only
    python -m benchmarks.adc_ion_vibration --stationary
    python -m benchmarks.adc_ion_vibration --stationary --geometric
    python -m benchmarks.adc_ion_vibration --mixed
    python -m benchmarks.adc_ion_vibration --larger
    python -m benchmarks.adc_ion_vibration --diagnose-upstream
    python -m benchmarks.adc_ion_vibration --compare-minima minima.jsonl --order 2

Use single-threaded BLAS. The independent electronic controls use explicit
determinants for RHF, spin orbitals and the hole-particle dual for UHF.
Finite differences reoptimize all orbitals. The real-space Dyson control
uses a common numerical integration grid for every displaced geometry.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist
from scipy.optimize import root

from electrolites.adc_ion_vibration import Scanner
from . import adc_df, radc_charged, radc_grad, uadc_grad
from .triplet_grad import _polish

ORIGIN = np.array([.15, -.17, .23])
FIELD = np.array([.034, -.015, .04])


def molecule(name, coords):
    """Diatomic length or equivalent H positions (±x, 0, z), in angstrom."""
    if name in ('H2O', 'NH2'):
        x, z = coords
        atom = f'{"O" if name == "H2O" else "N"} 0 0 0; H {x} 0 {z}; H {-x} 0 {z}'
    else:
        atom = f'{name.split("H")[0]} 0 0 0; H 0 0 {float(np.ravel(coords)[0])}'
    return gto.M(atom=atom, basis='sto-3g', verbose=0, charge=int(name.endswith('+')),
                 spin=int(name in ('BH+', 'BeH', 'NH2')))


def scanner(mol, sector, *, gpu=False, fit=False, jk=False, core=None, frozen=None, index=0,
            verify_count=None, dyson_response=True, **kwargs):
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if jk:
        mf = mf.density_fit(auxbasis=adc_df.JK)
    if verify_count is None:
        verify_count = not mol.spin and not core
    # Linear LiH has a fourfold CVS satellite at positions 4–7. End the
    # window before it, retaining two buffers for the main pole.
    nroots = 3 if mol.natm == 2 and sector == 'cvs-ip' else 4
    return Scanner(mf, sector, index=index, nroots=nroots, backend='gpu' if gpu else 'cpu',
                   auxbasis=adc_df.RI if fit else None, frozen=frozen, core_orbitals=core,
                   verify_count=verify_count, dyson_response=dyson_response, origin=ORIGIN, **kwargs)


def _spin_reference(mf, kind, core, eri, index):
    """Full spin-orbital control for larger, all-active bases.

    Build the explicit secular matrix, then exploit its diagonal satellite
    block via a sparse eigensolve. For RHF take one spin sector and duplicate
    only the equivalent partner Dyson orbital. In the EA hole-particle
    dual the occupied and virtual spaces change places.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh
    from .uadc_cvs import spin_orbital

    restricted = not mf.mol.spin
    m = mf.to_uhf() if restricted else mf.copy()
    if kind == 'ea':
        m.mo_occ = 1.-np.asarray(m.mo_occ)
        m.mo_energy = -np.asarray(m.mo_energy)
    holes = tuple(np.flatnonzero(occ) for occ in m.mo_occ)
    selected = holes if core is None else ((core, core) if restricted else core)
    data = spin_orbital(m, selected, ao_eri=eri)
    matrix = csr_matrix(data.matrix)
    if restricted:
        alpha = np.array([s == 0 for s, _ in data.orbitals], dtype=int)
        rows = np.array([sum(alpha[p] for p in h)-sum(alpha[p] for p in v) == 1
                         for h, v in data.configurations])
        matrix = matrix[rows, :][:, rows]
    v0 = np.random.default_rng(610).normal(size=matrix.shape[0])
    e, v = eigsh(matrix, k=index+2, which='SA', v0=v0, tol=1.e-13)
    if np.min(abs(np.delete(e, index)-e[index])) < 1.e-5:
        raise ValueError('choose an isolated root')
    vec = v[:, index]
    if np.linalg.norm(matrix @ vec-e[index]*vec) > 1.e-10:
        raise ArithmeticError('explicit spin control did not converge')
    if restricted:
        tmp = np.zeros(len(rows))
        tmp[rows] = vec
        vec = tmp
    moments = [t @ vec for t in data.transition]
    if kind == 'ea':
        moments = [np.roll(x, -len(h)) for x, h in zip(moments, holes)]
    if restricted:
        np.testing.assert_allclose(moments[1], 0., atol=1.e-9)
        moments[1] = moments[0]
    dyson = np.stack([c @ x for c, x in zip(m.mo_coeff, moments)])
    return data.mp2, e[index], float(np.sum(np.square(moments))), dyson


def _reference(mol, kind, index, *, field=None, fit=False, jk=False, frozen=None, core=None,
               sparse=False):
    """Direct energies, squared removal/addition amplitudes and AO vectors."""
    mf, shift = (uadc_grad if mol.spin else radc_grad).reference(
        mol, jk=jk, field=field, origin=ORIGIN)
    _polish(mf)
    eri = adc_df.ao_fit(mol) if fit else None
    if sparse:
        if frozen is not None:
            raise ValueError('use all-active spin reference')
        mp2, omega, pole, d = _spin_reference(mf, kind, core, eri, index)
        e0 = mf.e_tot+shift+mp2
        return np.array([e0+omega, e0]), pole, d
    if mol.spin:
        frozen = frozen or ((), ())
        data = adc_df.independent(mf, eri, kind, frozen, nroots=index+2, core=core)
        pole = data.p[index]
        d = np.stack([np.delete(c, skip, axis=1) @ x[:, index]
                      for c, x, skip in zip(mf.mo_coeff, data.x, frozen, strict=True)])
    else:
        data = radc_charged.determinants(mf, kind, frozen=frozen or (), core=core or (),
                                         eri=eri, nroots=index+2)
        pole = 2.*data.strength[index]
        d = np.stack([data.dyson[:, index]]*2)
    if np.min(abs(np.delete(data.energy, index)-data.energy[index])) < 1.e-5:
        raise ValueError('finite differences require an isolated reference root')
    e0 = mf.e_tot+shift+data.mp2
    return np.array([e0+data.energy[index], e0]), pole, d


def _grid_products(mol, orbitals):
    """Independent integral over Cartesian space. Form differences on the grid."""
    grid = dft.gen_grid.Grids(mol)
    grid.level = 4
    grid.build()
    gram = np.zeros((2, 2))
    for i in range(0, len(grid.coords), 8192):
        sl = slice(i, i+8192)
        values = np.zeros((2, len(grid.coords[sl]), 2))
        for a, scale, geometry, d in orbitals:
            values[a] += scale*(dft.numint.eval_ao(geometry, grid.coords[sl]) @ d.T)
        gram += np.einsum('ixs,jxs,x->ij', values, values, grid.weights[sl])
    return gram


def independent(p, u, field, *, step=.005, **options):
    """Displace nuclei alone and together with either sign of a field.

    The difference of second derivatives along (u,-F) and (u,F)
    gives 4 u.APT.F, including the nuclear field term. The phase on the
    numerical grid follows the central vector via an AO coefficient dot
    product, independent of the scanner's two-geometry integral.
    """
    mol, kind, index = p.mol, p.sector[-2:], p.index
    e0, pole, d = _reference(mol, kind, index, **options)
    np.testing.assert_allclose(e0, [p.energy, p.response.reference_energy], atol=2.e-8, rtol=0.)
    np.testing.assert_allclose(pole, p.pole_strength, atol=2.e-8, rtol=0.)
    np.testing.assert_allclose(np.sign(np.sum(d*p.dyson))*d, p.dyson, atol=3.e-8, rtol=0.)
    orbitals = [(0, 1., mol, d)]
    # The grid also differences tight core functions in Cartesian space.
    # Use a smaller step there while retaining the larger step for second
    # derivatives of energies and for the simultaneous nuclear/field probe.
    wave_step = min(step, .001) if options.get('core') else step
    second = np.zeros((3, 2))
    first = np.zeros(3)
    for j, sign in enumerate((0, -1, 1)):
        for k in (-2, -1, 1, 2):
            moved = mol.set_geom_(mol.atom_coords()+k*step*u, unit='Bohr', inplace=False)
            e, weight, orb = _reference(moved, kind, index, field=sign*k*step*field, **options)
            second[j] += (16 if abs(k) == 1 else -1)*(e-e0)/(12*step**2)
            if not sign:
                scale = {1: 8, -1: -8, 2: -1, -2: 1}[k]/(12*step)
                first += scale*np.r_[e-e0, weight-pole]
                if wave_step != step:
                    moved = mol.set_geom_(mol.atom_coords()+k*wave_step*u,
                                          unit='Bohr', inplace=False)
                    _, _, orb = _reference(moved, kind, index, **options)
                    scale *= step/wave_step
                orbitals.append((1, scale*np.sign(np.sum(d*orb)), moved, orb))
    return first, second[0], (second[1]-second[2])/4., _grid_products(mol, orbitals)


def errors(p, data, u, field=FIELD, **options):
    first, second, mixed, gram = independent(p, u, field, **options)
    gradient = np.array([np.sum(g*u) for g in (p.gradient, p.response.reference_gradient)])
    curvature = np.array([np.sum(data[k]*u) for k in
                          ('gradient_derivative', 'reference_gradient_derivative')])
    apt = np.array([data[k] @ field for k in ('dipole_derivative', 'reference_dipole_derivative')])
    return dict(gradient=float(abs(gradient-first[:2]).max()),
                curvature=float(abs(curvature-second).max()),
                apt=float(abs(apt-mixed).max()/np.linalg.norm(field)),
                pole=float(abs(data['pole_derivative']-first[2])),
                dyson=float(abs(data['dyson_gram']-gram).max()))


def _report(row):
    print(json.dumps(row, sort_keys=True), flush=True)
    for name, bound in [('gradient', 2.e-7), ('curvature', 2.e-7), ('apt', 2.e-6),
                        ('pole', 2.e-6), ('dyson', 3.e-6)]:
        if name in row and not row[name] < bound:
            raise AssertionError(f'{name} error exceeds {bound}')


def checks(gpu=False):
    """Displaced H2O and NH2. Include the (3,2) packed virtual ambiguity."""
    rng = np.random.default_rng(73420)
    for mol in (radc_grad.water(), uadc_grad.radical()):
        u = rng.normal(size=(mol.natm, 3))
        u /= np.linalg.norm(u)
        for sector in ('ip', 'ea', 'cvs-ip'):
            if sector == 'cvs-ip':
                frozen = None
                core = ((0,), (0,)) if mol.spin else (0,)
            else:
                frozen = ((0, 1), ()) if mol.spin else (0, 1)
                core = None
            for fit, jk in [(False, False), (True, True), (True, False), (False, True)]:
                options = dict(fit=fit, jk=jk, core=core, frozen=frozen)
                tic = perf_counter()
                scan = scanner(mol, sector, gpu=gpu, **options)
                data = scan.directional(u, step=.004, order=4)
                result = errors(scan.result, data, u, **options)
                _report(dict(name='NH2' if mol.spin else 'H2O', sector=sector, gpu=gpu,
                             elapsed=perf_counter()-tic, channel=scan.result.channel,
                             pole_strength=scan.result.pole_strength, **options, **result))


def covariance(h):
    """Translation by d changes the dipole by the actual state charge times d."""
    p = h.point
    xyz = p.mol.atom_coords()-p.response.origin
    unit = np.eye(3)
    rotations = np.cross(unit[:, None], xyz)
    residual = abs(h.pole_derivative.sum(axis=0)).max()
    residual = max(residual, abs(np.einsum('dax,ax->d', rotations, h.pole_derivative)).max())
    for force, gradient, apt, dipole, charge in [
            (h.hessian, p.gradient, h.apt, p.response.dipole, p.charge),
            (h.reference_hessian, p.response.reference_gradient, h.reference_apt,
             p.response.reference_dipole, p.mol.charge)]:
        rotated = np.einsum('dax,abxy->dby', rotations, force)
        polar = np.einsum('dax,axy->dy', rotations, apt)
        residual = max(residual, abs(force.sum(axis=0)).max(),
                       abs(rotated-np.cross(unit[:, None], gradient)).max(),
                       abs(apt.sum(axis=0)-charge*unit).max(),
                       abs(polar-np.cross(unit, dipole)).max())
    if h.dyson_gram is not None:
        residual = max(residual, abs(h.pole_derivative.ravel()-2*h.dyson_gram[0, 1:]).max())
    return float(residual)


def isotopes(h, reference=False):
    """Reduced mass and charged dipole at fixed center of mass for a stretch."""
    p = h.point
    force = h.reference_hessian if reference else h.hessian
    apt = h.reference_apt if reference else h.apt
    q = p.mol.charge if reference else p.charge
    axis = p.mol.atom_coords()[1]-p.mol.atom_coords()[0]
    axis /= np.linalg.norm(axis)
    k = axis @ force[1, 1] @ axis
    rows = []
    for isotope in (1.007825032, 2.014101778):
        m = np.array([p.mol.atom_mass_list(isotope_avg=True)[0], isotope])
        ir = h.ir(mass=m, reference=reference)
        reduced = m.prod()/m.sum()
        w = np.sqrt(k/(nist.AMU2AU*reduced))
        slope = axis @ apt[1] @ axis - q*m[1]/m.sum()
        strength = slope**2/reduced*(
            np.pi*nist.ALPHA**2*nist.AVOGADRO*nist.BOHR_SI/(3000*nist.AMU2AU))
        np.testing.assert_allclose(ir['frequency'], [w*nist.HARTREE2WAVENUMBER], atol=.02, rtol=0.)
        np.testing.assert_allclose(ir['ir_intensity'], [strength], atol=.003, rtol=0.)
        rows.append([float(ir[key][0]) for key in ('frequency', 'ir_intensity')])
    return rows


def _optimize(scan, name, x, *, reference=False, geometric=False):
    method = scan.as_reference() if reference else scan
    if geometric:
        from pyscf.geomopt import geometric_solver
        converged, m = geometric_solver.kernel(method, maxsteps=28, convergence_grms=2.e-7,
                                              convergence_gmax=5.e-7)
        if not converged:
            raise RuntimeError('geometry optimization did not converge')
        method(m)
        pos = m.atom_coords()
        return np.array([np.linalg.norm(pos[1]-pos[0])*nist.BOHR])

    def slope(v):
        _, gradient = method(molecule(name, v))
        return gradient[1, [0, 2]] if len(v) == 2 else gradient[1, [2]]

    result = root(slope, x, tol=1.e-7)
    if not result.success or np.max(abs(slope(result.x))) > 1.e-7:
        raise RuntimeError('symmetry-constrained optimization did not converge')
    return result.x


def _band_report(ground, ion, gpu):
    """VG, AH and a signed linear Dyson AH spectrum at the initial minimum."""
    vg, fc = ground.band(), ground.band(ion)
    pole = ground.band(ion, operator='pole')
    band = ground.band(ion, operator='dyson')
    grid = band.e00_ev + np.linspace(-.75, 1.85, 323)
    opts = dict(temperature=295., gamma_ev=.025, sigma_ev=.01)
    spec = band.spectrum(grid, backend='gpu' if gpu else 'cpu', **opts)
    if gpu:
        cpu = band.spectrum(grid, **opts)
        for key in ('integrated_weight', 'density', 'fc_density'):
            np.testing.assert_allclose(spec[key], cpu[key], atol=1.e-8, rtol=1.e-10)
    lines = band.lines(40 if len(band.frequency) == 1 else 21)
    return dict(e00_ev=band.e00_ev, vg_ev=vg.e00_ev, pole_strength=band.pole_strength,
                vertical_ev=band.info['vertical_energy_ev'], zero_fc=float(fc.lines(0)['weight'][0]),
                pole_00=float(pole.lines(0)['weight'][0]),
                linear_00=float(lines['weight'][0]), linear_0K_total=lines['total_weight'],
                linear_0K_missing=lines['missing_weight'], area_295K=spec['integrated_weight'],
                total_295K=spec['total_weight'], j=band.duschinsky.tolist(),
                initial_cm=band.frequency.tolist(), final_cm=band.final_frequency.tolist())


def stationary(gpu=False, geometric=False, mixed=False, order=4, selected=None):
    """Two minima and two full Hessians per band, including charged references."""
    cases = ([('H2O', 'ip', True), ('NH2', 'cvs-ip', True)] if mixed else
             [('BeH+', 'ip', False), ('BeH+', 'ea', False), ('LiH', 'cvs-ip', False),
              ('BH+', 'ip', True), ('BH+', 'ea', True), ('BH+', 'cvs-ip', True)])
    for name, sector, fit in cases:
        if selected is not None and (name, sector) != selected:
            continue
        tic = perf_counter()
        x = {'H2O': [.78, .60], 'NH2': [.77, .65],
             'LiH': [1.55], 'BeH+': [1.36], 'BH+': [1.24]}[name]
        mol = molecule(name, x)
        core = (((0,), (0,)) if mol.spin else (0,)) if sector == 'cvs-ip' else None
        opts = dict(core=core, fit=fit, jk=fit)
        # This benchmark targets the main pole. Do not track very weak,
        # almost collinear satellites by normalized overlap alone.
        scan = scanner(mol, sector, gpu=gpu, min_weight=.15, **opts)
        x0 = _optimize(scan, name, x, reference=True, geometric=geometric)
        ground = scan.hessian(order=order, step=.002)
        x1 = _optimize(scan, name, x0, geometric=geometric)
        ion = scan.hessian(order=order, step=.002)
        residual = max(covariance(ground), covariance(ion))
        if residual > (4.e-5 if order == 2 else 3.e-6):
            raise AssertionError(f'rigid transformation error {residual}')
        row = _band_report(ground, ion, gpu)
        if not mixed:
            row.update(initial_isotopes=isotopes(ground, True), ion_isotopes=isotopes(ion))
        direction = np.zeros((mol.natm, 3))
        direction[1, 2] = 1.
        # Independent energies and AO grid at the relaxed ion, including
        # its gradient, second derivatives and electronic Dyson derivative.
        data = dict(gradient_derivative=ion.hessian[1, :, 2],
                    reference_gradient_derivative=ion.reference_hessian[1, :, 2],
                    dipole_derivative=ion.apt[1, 2], reference_dipole_derivative=ion.reference_apt[1, 2],
                    pole_derivative=ion.pole_derivative[1, 2],
                    dyson_gram=ion.dyson_gram[np.ix_([0, 6], [0, 6])])
        if order == 4:
            row.update(errors(ion.point, data, direction, **opts))
        _report(dict(name=name, sector=sector, initial_ang=x0.tolist(), ion_ang=x1.tolist(),
                     charge=ion.point.charge, channel=ion.point.channel, fit=fit, gpu=gpu,
                     geometric=geometric, order=order, covariance=residual,
                     min_overlap=min(s.overlap for s in (*ground.samples, *ion.samples)),
                     elapsed=perf_counter()-tic, **row))


def larger(gpu=False):
    """Independent reoptimized energy, pole and Dyson checks, cc-pVDZ."""
    rng = np.random.default_rng(120016)
    for mol in (radc_grad.water('cc-pvdz'), uadc_grad.radical(basis='cc-pvdz')):
        u = rng.normal(size=(mol.natm, 3))
        u /= np.linalg.norm(u)
        for sector in ('ip', 'ea', 'cvs-ip'):
            tic = perf_counter()
            core = (((0,), (0,)) if mol.spin else (0,)) if sector == 'cvs-ip' else None
            opts = dict(fit=sector != 'ip', jk=sector == 'ea', core=core)
            scan = scanner(mol, sector, gpu=gpu, **opts)
            data = scan.directional(u, step=.004, order=4)
            result = errors(scan.result, data, u, sparse=True, **opts)
            _report(dict(name='NH2' if mol.spin else 'H2O', sector=sector, gpu=gpu,
                         basis='cc-pvdz', elapsed=perf_counter()-tic, channel=scan.result.channel,
                         pole_strength=scan.result.pole_strength, **opts, **result))


def compare_minima(row, order):
    """Repeat both Cartesian stencils at the same pair of optimized geometries."""
    tic = perf_counter()
    name, kind, fit = row['name'], row['sector'], row['fit']
    x, y = np.asarray(row['initial_ang']), np.asarray(row['ion_ang'])
    if x.shape != y.shape or x.shape not in ((1,), (2,)):
        raise ValueError('use the stationary or mixed benchmark geometries')
    mol = molecule(name, x)
    core = (((0,), (0,)) if mol.spin else (0,)) if kind == 'cvs-ip' else None
    pairs, bands = [], []
    for gpu in (False, True):
        scan = scanner(mol, kind, gpu=gpu, min_weight=.15, fit=fit, jk=fit, core=core)
        a = scan.hessian(order=order)
        steps = max(1, int(np.ceil(np.linalg.norm(y-x)/.15)))
        for step in np.linspace(x, y, steps+1)[1:]:
            scan(molecule(name, step))
        b = scan.hessian(order=order)
        pairs.append((a, b))
        bands.append(a.band(b, operator='dyson'))

    errors = {}

    def compare(key, cpu, device, limit):
        err = float(np.max(abs(np.asarray(cpu)-device)))
        if not err < limit:
            raise AssertionError(f'{key} error {err} >= {limit}')
        errors[key] = max(err, errors.get(key, 0.))

    for i, (cpu, device) in enumerate(zip(*pairs)):
        compare('energy', cpu.point.energy, device.point.energy, 2.e-8)
        for key in ('hessian', 'reference_hessian', 'apt', 'reference_apt',
                    'pole_derivative', 'dyson_gram'):
            compare(key, getattr(cpu, key), getattr(device, key), 3.e-6)
        a, b = (h.ir(reference=i == 0) for h in (cpu, device))
        compare('frequency', a['frequency'], b['frequency'], .02)
        compare('ir_intensity', a['ir_intensity'], b['ir_intensity'], .004)
    compare('e00_ev', bands[0].e00_ev, bands[1].e00_ev, 1.e-6)
    grid = bands[0].e00_ev+np.linspace(-.75, 1.85, 323)
    a, b = (band.spectrum(grid, gamma_ev=.025, sigma_ev=.01, temperature=295., backend=backend)
            for band, backend in zip(bands, ('cpu', 'gpu')))
    compare('density', a['density'], b['density'], 5.e-5)
    compare('integrated_weight', a['integrated_weight'], b['integrated_weight'], 5.e-7)
    _report(dict(name=name, sector=kind, fit=fit, order=order, errors=errors,
                 elapsed=perf_counter()-tic))


def diagnose_upstream():
    """Isolate packed-axis dispatch in unmodified PySCF EA actions."""
    import pyscf
    from pyscf.adc import radc_ao2mo, radc_ea, uadc_ea
    from electrolites import adc_vibration

    for m, frozen in [(radc_grad.water(), (0, 1)), (uadc_grad.radical(), ((0, 1), ()))]:
        s = scanner(m, 'ea', frozen=frozen)
        adc = s._solver(adc_vibration._reference(s.base, m), frozen)
        es = adc._adc_es
        eris = adc.transform_integrals()
        native = (uadc_ea if m.spin else radc_ea).matvec
        row = dict(pyscf=pyscf.__version__, spin=m.spin, packed=eris.ovvv.shape,
                   native_unpacked=radc_ao2mo.unpack_eri_1(eris.ovvv, 2).shape)
        for name, fn in [('native', native), ('local', es.matvec.__func__)]:
            try:
                sigma = fn(es, es.get_imds(eris), eris)
                row[name] = float(max(np.linalg.norm(sigma(v.copy())-e*v)
                                      for e, v in zip(es.E, es.U.T)))
            except ValueError as exc:
                if name != 'native':
                    raise
                row[name] = str(exc)
        _report(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--stationary', action='store_true')
    parser.add_argument('--geometric', action='store_true')
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--larger', action='store_true')
    parser.add_argument('--diagnose-upstream', action='store_true')
    parser.add_argument('--compare-minima', type=Path,
                        help='CPU/A100 comparison using a stationary or mixed benchmark JSONL')
    parser.add_argument('--order', type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    if args.geometric and not args.stationary:
        parser.error('--geometric requires --stationary')
    if args.compare_minima is not None:
        if args.cpu_only or args.stationary or args.mixed or args.larger or args.diagnose_upstream:
            parser.error('--compare-minima runs a separate CPU/A100 comparison')
        for line in args.compare_minima.read_text().splitlines():
            if line.strip():
                compare_minima(json.loads(line), args.order)
        return
    if args.diagnose_upstream:
        diagnose_upstream()
    for gpu in ([False] if args.cpu_only else [False, True]):
        if args.stationary:
            stationary(gpu, args.geometric, order=args.order)
        if args.mixed:
            stationary(gpu, mixed=True, order=args.order)
        if args.larger:
            larger(gpu)
        if not (args.stationary or args.mixed or args.larger or args.diagnose_upstream):
            checks(gpu)


if __name__ == '__main__':
    main()
