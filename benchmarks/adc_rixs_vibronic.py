"""Independent oscillator, electronic and thermal controls for vibrational RIXS.

python -m benchmarks.adc_rixs_vibronic --holstein [--gpu]
python -m benchmarks.adc_rixs_vibronic --molecule [--gpu]
python -m benchmarks.adc_rixs_vibronic --adcc [--gpu]
python -m benchmarks.adc_rixs_vibronic --lih [--gpu]
"""
import argparse
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data import nist
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_hermite, gammaln, roots_hermite

from electrolites import adc_ee, adc_rixs, adc_rixs_vibronic as rv
from . import adc_df, adc_rixs as electronic

H = nist.HARTREE2EV
EV = H/nist.HARTREE2WAVENUMBER
KB = nist.BOLTZMANN*H/nist.HARTREE2J


def _maximum(a):
    return float(np.max(abs(a)))


def model(ce, ve, absorption, emission, *, cg=None, vg=None):
    """Small electronic model, inputs in eV."""
    return dict(core_energy=np.asarray(ce)/H, valence_energy=np.asarray(ve)/H,
                core_indices=np.arange(len(ce)), valence_indices=np.arange(len(ve)),
                core_groups=cg or tuple((i,) for i in range(len(ce))),
                valence_groups=vg or tuple((i,) for i in range(len(ve))),
                absorption=np.asarray(absorption, complex), emission=np.asarray(emission, complex),
                backend='cpu')


def _fock(quantum, coupling, detuning, count):
    """Two oscillator resolvent in the undisplaced ground basis."""
    levels = np.arange(count)
    eig = [eigh_tridiagonal(w*levels, m*np.sqrt(levels[1:]))
           for w, m in zip(quantum, coupling, strict=True)]
    (e, q), (f, r) = eig
    z = e[:, None]+f[None, :]
    rhs = np.outer(q[0], r[0])
    return q @ (rhs/(z-detuning[:, None, None])) @ r.T


def holstein(strength, *, gpu=False):
    """Geondzhian and Gilmore, PRB 101, 214307, Eq. 4 and Fig. 1."""
    energy = 500.
    quantum = np.array([.030, .075])
    gamma = .4
    coupling = np.full(2, strength*gamma/2.)
    displacement = -np.sqrt(2.)*coupling/quantum
    vec = np.array([1., 0., 0.])
    sample = model([energy], [8.], [vec], [[vec]])
    modes = rv.Harmonic(quantum/EV, [displacement], [np.zeros(2)])
    delta = np.array([-.35, -.07, 0., .13, .42])
    result = rv.amplitudes(sample, modes, energy+delta, gamma_ev=gamma, include_ground=True,
                           max_core={.25: 34, .5: 62, 1.: 126}[strength], max_final=6,
                           device='gpu' if gpu else 'cpu')
    values = result['tensor'][:, 0, 0, :, 0, 0]/H
    nv = result['final_quanta']
    z = delta+.5j*gamma
    small = _fock(quantum, coupling, z, 220)[:, nv[:, 0], nv[:, 1]]
    exact = _fock(quantum, coupling, z, 270)[:, nv[:, 0], nv[:, 1]]
    err = _maximum(values-exact)
    conv = _maximum(small-exact)
    assert conv < 1.e-10 and err < 1.e-10, (err, conv)
    assert_allclose(result['line_ev'][0, 0], nv @ quantum, atol=1.e-14)
    assert_allclose(result['core_coverage'], 1., atol=1.e-12, rtol=0.)
    # Summing two single-mode spectra would give no (1,1) satellite.
    peak = abs(_fock(quantum, coupling, np.array([.5j*gamma]), 270)[0])**2
    assert peak[1, 1] > 1.e-6
    return dict(gpu=gpu, strength=strength, tensor=err, convergence=conv,
                zero_zero=result['core_origin_ev'][0], fundamental1=peak[1, 0],
                fundamental2=peak[0, 1], combination=peak[1, 1])


def _wave(x, ground, freq, center, rotation, levels):
    """Normalized oscillator wavefunctions on a shared laboratory grid."""
    q = ((x-center)/np.sqrt(ground)) @ rotation*np.sqrt(freq)
    values = np.ones((len(levels), len(x)))
    for axis in range(len(freq)):
        n = levels[:, axis, None]
        norm = np.exp(-.5*(n*np.log(2.)+gammaln(n+1)))
        z = q[:, axis]
        values *= norm*eval_hermite(n, z)*np.exp(-.5*z**2)
    return values*np.prod(freq/(ground*np.pi))**.25


def _grid(dim, order):
    """Integrate in dimensionless ground coordinates."""
    x, w = roots_hermite(order)
    mesh = np.stack(np.meshgrid(*([np.arange(order)]*dim), indexing='ij'), axis=-1)
    idx = mesh.reshape(-1, dim)
    return x[idx], (w*np.exp(x*x))[idx].prod(axis=1)


def _surface(ground, model, name, row):
    if row < 0:
        return ground, np.zeros_like(ground), np.eye(len(ground))
    omega = getattr(model, name+'_frequency')
    rotation = getattr(model, name+'_rotation')
    return (ground if omega is None else omega[row],
            np.array(getattr(model, name+'_displacement')[row]),
            np.eye(len(ground)) if rotation is None else rotation[row])


def _origin(ground, surface, vertical_ev):
    omega, minimum, rotation = surface
    force = (rotation*omega**2) @ rotation.T
    center = minimum/np.sqrt(ground)
    return vertical_ev+.5*EV*(omega.sum()-ground.sum()-center @ force @ center)


def _residues(a, b):
    return np.einsum('fcy,cx->fcyx', np.concatenate((a.conj()[None], b)), a)


def _sum(sample, model, result, polarization, loss, width, order, *, groups):
    """Quadrature and explicit scattering paths, with weights in the lab frame."""
    x, gamma = result['incident_ev'], result['gamma_ev']
    vg, vc, vf = (result[s+'_quanta'] for s in ('initial', 'core', 'final'))
    ce = sample['core_energy']*H
    fe = np.r_[0., sample['valence_energy']*H]
    weights = result['initial_weight']
    omega = model.frequency
    grid, w = _grid(len(omega), order)
    ground = _wave(grid, omega, *_surface(omega, model, '', -1), vg)
    residues = _residues(sample['absorption'], sample['emission'])
    shape = (len(x), len(vg), len(fe), len(vf), 3, 3)
    tensor = np.zeros(shape, complex)
    direct = np.zeros(shape[:-2])
    target = np.zeros((len(vg), len(fe), len(vf)))
    pc, pa = polarization[1].conj(), polarization[0]
    core = []
    for group in groups:
        index = group[0]
        well = _surface(omega, model, 'core', index)
        wc = _wave(grid, omega, *well, vc)
        absorptions = (wc*w) @ ground.T
        origins = _origin(omega, well, ce[index])+(vc @ well[0])*EV
        core.append((wc, absorptions, origins, gamma[index], residues[:, list(group)].sum(axis=1)))
    for f, vertical in enumerate(fe):
        well = _surface(omega, model, 'valence', f-1)
        wf = _wave(grid, omega, *well, vf)
        final = _origin(omega, well, vertical)+(vf @ well[0])*EV
        target[:, f] = final[None]-(vg @ omega)[:, None]*EV
        for wc, absorptions, origins, full, residue in core:
            emit = (wf*w) @ wc.T
            for i, gi in enumerate(vg @ omega):
                denominators = origins[None]-gi*EV-x[:, None]-.5j*full
                # Each column is one vibrational path. In these controls
                # different core quanta have distinct poles.
                paths = H*(emit*absorptions[:, i])[None]/denominators[:, None, :]
                tensor[:, i, f] += paths.sum(axis=-1)[:, :, None, None]*residue[f]
                direct[:, i, f] += (abs(paths)**2).sum(axis=-1)*abs(pc @ residue[f] @ pa)**2
    photon = nist.ALPHA**4*x[:, None]*np.maximum(x[:, None]-loss, 0.)**3/H**4
    coherent = abs(pc @ tensor @ pa)**2
    maps = []
    for lines in (coherent, direct):
        out = np.zeros_like(photon)
        for i, f, n in product(range(len(vg)), range(len(fe)), range(len(vf))):
            half = .5*width[f]
            profile = half/(np.pi*((loss-target[i, f, n])**2+half**2))
            out += weights[i]*np.outer(lines[:, i, f, n], profile)
        maps.append(out*photon)
    return tensor, target, maps


def _reference(sample, data):
    v, c, a, b = data
    return dict(sample, valence_energy=v, core_energy=c,
                absorption=a.sum(axis=0), emission=b.sum(axis=0))


def _checks(sample, external, modes, *, gpu, groups, max_core=7, max_final=3,
            max_initial=2, order=32, temperature=345., reference_modes=None):
    centers = sample['core_energy']*H
    x = np.unique(np.r_[centers-.23, centers, centers+.17])
    y = np.unique(np.concatenate([v+np.linspace(-.5, .8, 121)
                                  for v in np.r_[0., sample['valence_energy']*H]]))
    gamma = np.repeat(np.linspace(.21, .37, len(groups)), list(map(len, groups)))
    widths = np.linspace(.07, .12, len(sample['valence_energy'])+1)
    pol = np.array([[1., 1j, -1.], [1j, -1., 1j]])/np.sqrt(3.)
    opts = dict(include_ground=True, max_initial=max_initial, max_core=max_core,
                max_final=max_final, temperature=temperature, gamma_ev=gamma,
                device='gpu' if gpu else 'cpu')
    result = rv.amplitudes(sample, modes, x, **opts)
    spec = rv.spectrum(sample, modes, x, y, fwhm_ev=widths, polarization=pol,
                       block_size=4, **opts)
    target_modes = modes if reference_modes is None else reference_modes
    ref, line, maps = _sum(external, target_modes, result, pol, y, widths, order, groups=groups)
    # Align a single electronic sign per *final state* from the on-site
    # signed residues, independent of all oscillator levels and photons.
    residues, active = [_residues(r['absorption'], r['emission']) for r in (external, sample)]
    overlap = np.zeros(len(widths))
    error = 0.
    for g in groups:
        p, q = (r[:, list(g)].sum(axis=1) for r in (residues, active))
        overlap += np.einsum('fij,fij->f', p.conj(), q).real
    signs = np.where(overlap < 0., -1., 1.)
    assert signs[0] == 1.
    for g in groups:
        p, q = (r[:, list(g)].sum(axis=1) for r in (residues, active))
        error = max(error, _maximum(p-signs[:, None, None]*q))
    actual = result['tensor']*signs[None, None, :, None, None, None]
    delta = abs(ref-actual)
    unit = result['initial_quanta'] @ modes.frequency*EV
    norm = np.prod(1.-np.exp(-modes.frequency*EV/(KB*temperature)))
    assert_allclose(result['initial_weight'], norm*np.exp(-unit/(KB*temperature)), atol=1.e-13)
    err = dict(residue=error, line=_maximum(line-result['line_ev']), ground=_maximum(delta[:, :, 0]),
               valence=_maximum(delta[:, :, 1:]), total=_maximum(spec['total']-maps[0])/maps[0].max(),
               direct=_maximum(spec['direct']-maps[1])/maps[1].max())
    assert max(err.values()) < 2.e-6, err
    return dict(gpu=gpu, retained=float(result['retained_population']),
                coverage=float(result['core_coverage'].min()),
                ground_peak=_maximum(ref[:, :, 0]), valence_peak=_maximum(ref[:, :, 1:]), **err)


def rotated(nc, nv):
    """A reproducible two-mode control with independent curvatures and rotations."""
    r = np.random.default_rng(951)

    def matrices(n):
        q = r.uniform(-.55, .71, n)
        return np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]).transpose(2, 0, 1)

    ground = np.array([582., 1131.])
    return rv.Harmonic(ground, r.uniform(-.65, .65, (nc, 2)), r.uniform(-.82, .82, (nv, 2)),
                       ground*r.uniform(.78, 1.17, (nc, 2)), ground*r.uniform(.87, 1.2, (nv, 2)),
                       matrices(nc), matrices(nv))


def molecule(charge, *, gpu=False, fit=False, both=False, adcc=False, ncvs=2):
    """Use physical peroxide scattering moments with deliberately imposed wells."""
    mf = electronic.reference(charge)
    core = tuple(range(ncvs))
    frozen = () if adcc else tuple(range(2, 5 if both else 7))
    opts = dict(gpu=gpu, auxbasis=adc_df.RI if fit else None, nroots=3)
    a = adc_ee.solve(mf, frozen=(core+frozen,)*2 if charge else core+frozen, **opts)
    b = adc_ee.solve(mf, frozen=((frozen,)*2 if charge else frozen) if frozen else None,
                     ncvs=ncvs, include_double_core=both, **opts)
    sample = adc_rixs.analyze(a, b, origin=electronic.ORIGIN)
    reference = (electronic.adcc_reference(mf, sample) if adcc else
                 electronic.determinant_reference(mf, sample, frozen, fit=fit))
    external = _reference(sample, reference)
    modes = rotated(3, 3)
    assert all(len(g) == 1 for g in sample['core_groups']+sample['valence_groups'])
    checks = _checks(sample, external, modes, gpu=gpu, groups=sample['core_groups'], order=42)
    return dict(charge=charge, ncvs=ncvs, fit=fit, both=both, adcc=adcc, **checks)


def _radial(mol):
    """Independent finite differences of singlet determinant energies."""
    from . import adc_cvs_quadratic as q, radc_cvs, radc_grad, uadc_xas
    from .triplet_grad import _polish

    cache = {}

    def values(t):
        if t not in cache:
            moved = q._moved(mol, np.array([[0., 0., 0.], [0., 0., t]]))
            mf = radc_grad.reference(moved)[0]
            _polish(mf)
            ref = uadc_xas.determinants(mf.to_uhf(), ((0,),)*2, nroots=3,
                                        spin_basis=radc_cvs._highest_weight, mixed_valence_roots=1)
            assert_allclose(ref.energy[2], ref.energy[3], atol=1.e-10, rtol=0.)
            e = mf.e_tot+ref.mp2
            cache[t] = np.r_[e, e+ref.energy]
        return cache[t]

    gradient = q._first(values, .014)
    stiffness = q._second(values, .014)[0]
    assert abs(gradient[0]) < 1.e-8
    return gradient[1:], stiffness


def lih(*, gpu=False):
    """Three core resonances and one valence state at a frozen-core MP2 minimum."""
    from . import adc_cvs_vibration as cv, adc_vibration as av

    mol = av.diatomic('Li', 1.5271384893495863)
    scan = cv.scanner(mol, 'water', nroots=4, gpu=gpu)
    direction = np.zeros((2, 3))
    direction[1, 2] = 1.
    q = scan.quadratic(direction, step=.006)
    assert _maximum(scan.result.response.reference_gradient) < 1.e-8
    # At a diatomic minimum the radial force constant fixes the entire
    # Cartesian Hessian. Use the same ground reference for both legs.
    stretch = np.array([0., 0., -1., 0., 0., 1.])
    hessian = q.reference_quadratic[0, 0]*np.outer(stretch, stretch)
    pair = cv.scanner(mol, 'water', index=1, nstates=2, nroots=4, gpu=gpu)
    val = av.scanner(mol, 0, frozen=[0], gpu=gpu)
    pair(mol)
    val(mol)
    for match in (val, pair):
        assert_allclose(match.result.response.reference_energy, q.point.response.reference_energy,
                        atol=1.e-10, rtol=0.)
    cg = [s.result.response.gradient for s in (scan, pair, pair)]
    vg = [val.result.response.gradient]
    a = adc_ee.solve(scan.base, 3, frozen=[0], gpu=gpu)
    b = adc_ee.solve(scan.base, 3, ncvs=1, gpu=gpu)
    sample = adc_rixs.analyze(a, b, valence_indices=[0])
    assert_allclose(sample['core_energy'], scan.result.energies[:3], atol=1.e-9, rtol=0.)
    assert_allclose(sample['valence_energy'], val.result.energies[:1], atol=1.e-9, rtol=0.)
    external = _reference(sample, electronic.determinant_reference(scan.base, sample, ()))
    gradient, stiffness = _radial(mol)
    assert_allclose(gradient, np.array(vg+cg)[:, 1, 2], atol=1.e-8, rtol=0.)
    assert_allclose(q.reference_quadratic[0, 0], stiffness, atol=1.e-8, rtol=0.)
    for isotope in (1.007825032, 2.014101778):
        mass = np.array([mol.atom_mass_list(isotope_avg=True)[0], isotope])
        modes = rv.vertical_gradient(mol, hessian, cg, vg, mass=mass)
        reduced = nist.AMU2AU*mass.prod()/mass.sum()
        omega = np.sqrt(stiffness/reduced)
        k = -gradient/np.sqrt(reduced*omega**3)
        # The radial coordinate is oriented from Li to H. A common reversal
        # of a normal mode changes the phase of every odd oscillator.
        k *= np.sign(k[0]*modes.valence_displacement[0, 0])
        target = rv.Harmonic(np.array([omega*nist.HARTREE2WAVENUMBER]), k[1:, None], k[:1, None])
        errors = _checks(sample, external, modes, gpu=gpu, groups=((0,), (1, 2)), max_core=18,
                         max_final=8, max_initial=3, temperature=500., order=70, reference_modes=target)
        yield dict(isotope=isotope, frequency=modes.frequency[0],
                   core_displacement=modes.core_displacement[:, 0].tolist(),
                   valence_displacement=modes.valence_displacement[0, 0],
                   stiffness=stiffness, gradient_error=_maximum(gradient-np.array(vg+cg)[:, 1, 2]),
                   **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for key in ('holstein', 'molecule', 'adcc', 'lih'):
        group.add_argument('--'+key, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.holstein:
        rows = (holstein(s, gpu=args.gpu) for s in (.25, .5, 1.))
    elif args.molecule:
        rows = (molecule(c, fit=f, both=d, gpu=args.gpu)
                for c, f, d in product((0, 1), (False, True), (False, True)))
    elif args.adcc:
        rows = (molecule(c, adcc=True, ncvs=h, gpu=args.gpu)
                for c, h in product((0, 1), (1, 2)))
    else:
        rows = lih(gpu=args.gpu)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
