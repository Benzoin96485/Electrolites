"""Finite-field ADC MCD controls from determinants and the author archive.

python -m benchmarks.adc_mcd_field [--gpu]
python -m benchmarks.adc_mcd_field --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_mcd_field --augmented 3 6 9
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import adc_ee, adc_mcd_b, mcd
from . import adc_cvs_soc as cvs, adc_soc as soc, adc_two_photon as tpa
from .adc_polarizability import author_modules

CASES = {
    'water': (3, (), False, {}),
    'water-ri': (3, (0, 6), True, {}),
    'oxygen': (2, (), False, dict(core_orbitals=(0,))),
    'two-core-ri': (3, (), True, dict(core_orbitals=(0, 2), correlate_core=True,
                                      include_double_core=True)),
    'hydrogen': (2, (), False, {}),
}
H4 = 'H 0 0 0; H .74 0 .04; H -.2 1.77 .23; H .52 1.87 .57'


def _operators(mf, ns, nt, frozen, fit, projection, origin):
    """Independent spin-orbital determinants, including ladder partners."""
    levels, d = soc.determinants(mf, frozen, ns, nt, soc._fit(mf.mol, fit), **projection)
    c = mf.mo_coeff[:, [k for k in range(len(mf.mo_occ)) if k not in frozen]]
    dm = c @ (d[:, :, 0, 0]+d[:, :, 1, 1]) @ c.T
    with mf.mol.with_common_orig(origin):
        so, dipole = soc._interaction_matrices(mf, frozen, d, 'scf', ns)
        angular = -1j*mf.mol.intor('int1e_cg_irxp', comp=3)
    # Spin comes from the trace of every spin block, including spin flips.
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    spin = .5*np.einsum('ast,ijtspp->aij', pauli, d)
    zeeman = np.einsum('apq,ijqp->aij', angular, dm)+nist.G_ELECTRON*spin
    momentum = 1j*np.einsum('apq,ijqp->aij', mf.mol.intor('int1e_ipovlp', comp=3), dm)
    return np.diag(levels)+so, zeeman, dipole, momentum, dm


def _wave(mol, normal, gap, pairs, dm, u):
    """Direct real-space integration of exp(-ik.r) p at each photon energy."""
    grid = dft.gen_grid.Grids(mol).set(level=6, prune=None).build()
    ao = dft.numint.eval_ao(mol, grid.coords, deriv=1)
    projection = -1j*nist.ALPHA*(grid.coords @ normal)
    for (i, j), energy in zip(pairs, gap, strict=True):
        weights = grid.weights*np.exp(projection*energy)
        p = -1j*((ao[0].T*weights) @ ao[1:])
        density = np.einsum('i,ijqp,j->qp', u[:, i].conj(), dm, u[:, j])
        yield np.einsum('apq,qp->a', p, density)


def determinants(name, gpu=False):
    """Compare a tilted field before state interaction and both helicities."""
    n, frozen, fit, projection = CASES[name]
    mf = soc.reference(atom=H4 if name == 'hydrogen' else None)
    channels = [adc_ee.solve(mf, n, gpu=gpu, triplet=t, frozen=frozen,
                             auxbasis='cc-pvdz-ri' if fit else None, **projection)
                for t in (False, True)]
    point = np.array([.31, -.17, .28])
    device = 'gpu' if gpu else 'cpu'
    model = mcd.from_adc(*channels, origin=point, somf_device=device)
    assert model.metadata['backend'] == model.metadata['somf_device'] == device
    assert tuple(model.metadata.get('core_orbitals', ())) == projection.get('core_orbitals', ())
    h, z, mu, p, dm = _operators(mf, *(len(a.E) for a in channels),
                                frozen, fit, projection, point)
    normal = np.array([2., -2., 1.])/3.
    x = np.array([1., 1., 0.])/np.sqrt(2.)
    y = np.cross(normal, x)
    b = -37.
    e0 = np.linalg.eigvalsh(h)[0]
    e, u = eigh(h+b*nist.BOHR_MAGNETON/nist.HARTREE2J*np.einsum('a,aij->ij', normal, z))
    assert np.diff(e).min() > 1.e-10, (name, e, np.diff(e))
    # Artificial thermal stress test, so excited multiplets actually contribute.
    temperature = (e[1]-e[0])/2*nist.HARTREE2J/nist.BOLTZMANN
    weights = np.exp(-2*(e-e[0])/(e[1]-e[0]))
    weights /= sum(weights)
    plane = name == 'hydrogen'
    initial = 1 if plane else len(e)
    r = mcd.analyze(model, b, direction=normal, temperature=temperature,
                    ninitial=initial, semiclassical=plane)
    pairs = [(i, j) for i in range(initial) for j in range(i+1, len(e))]
    i, j = np.array(pairs).T
    assert_allclose(r['initial'], i)
    assert_allclose(r['final'], j)
    errors = {}

    def compare(key, expected, tol):
        assert_allclose(r[key][0], expected, rtol=0, atol=tol)
        errors[key] = float(np.max(abs(r[key][0]-expected)))

    compare('levels', e-e0, 2.e-9)
    compare('populations', weights, 1.e-9)
    gap = e[j]-e[i]
    moments = dict(length=(u.conj().T @ mu @ u)[:, i, j].T,
                   velocity=(u.conj().T @ p @ u)[:, i, j].T)
    if plane:
        moments['semiclassical'] = np.array(list(_wave(mf.mol, normal, gap, pairs, dm, u)))
    for gauge, v in moments.items():
        scale = weights[i]*(gap if gauge == 'length' else 1./gap)
        left = .5*abs(v @ (x-1j*y))**2*scale
        right = .5*abs(v @ (x+1j*y))**2*scale
        compare('f_'+gauge, left+right, 2.e-8)
        compare('df_'+gauge, left-right, 2.e-8)
    return dict(name=name, gpu=gpu, n=len(e), pairs=len(pairs), errors=errors,
                df_max=float(np.max(abs(r['df_length']))))


def argon(gpu=False):
    """Analytic Ar 2p^5 s^1 model in the orbital, hole-spin, electron-spin basis."""
    mf = soc.reference(basis='6-31g', atom='Ar 0 0 0')
    frozen = cvs.shell(mf)
    s, t = (adc_ee.solve(mf, 1, gpu=gpu, core_orbitals=cvs.P_SHELL, frozen=frozen,
                         triplet=w) for w in (False, True))
    assert len(s.E) == len(t.E) == 3
    model = mcd.from_adc(s, t, somf_device='gpu' if gpu else 'cpu')
    a, = [i for i in range(mf.mol.nelec[0], len(mf.mo_occ)) if i not in frozen]
    c = mf.mo_coeff[:, list(cvs.P_SHELL)+[a]]
    g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mf.mol.intor('int2e'), c, c, c, c, optimize=True)
    et = mf.mo_energy[a]-mf.mo_energy[cvs.P_SHELL[0]]-g[0, 0, -1, -1]
    exchange = 2.*g[0, -1, 0, -1]
    p = c[:, :3]
    zeta = np.linalg.norm(p.T @ soc._integrals(mf, mf.make_rdm1()) @ p)/np.sqrt(6.)
    r = p.T @ mf.mol.intor('int1e_r', comp=3) @ c[:, -1]
    strength = 2.*np.sum(r**2)/3.
    # S_h.S_e = 1/4 - P_singlet. The magnetic quantum number of the
    # hole is opposite to that of the electron removed from the p shell.
    singlet = np.array([0., 1., -1., 0.])/np.sqrt(2.)
    projector = np.kron(np.eye(3), np.outer(singlet, singlet))
    lz = np.diag([1., 0., -1.])
    sz = np.diag([.5, -.5])
    flip = np.kron(np.diag([1., 1.], 1), np.diag([1.], -1))/np.sqrt(2.)
    orbital_spin = np.kron(np.kron(lz, sz)+flip+flip.T, np.eye(2))
    field = np.kron(lz, np.eye(4))+nist.G_ELECTRON*np.kron(np.eye(3), np.diag([1., 0., 0., -1.]))
    h0 = et*np.eye(12)+exchange*projector-zeta*orbital_spin
    # A positive helicity projects onto m_l=+1 and the spin singlet.
    errors = []
    for b in (-7., 7., 700.):
        e, u = eigh(h0+b*nist.BOHR_MAGNETON/nist.HARTREE2J*field)
        assert np.diff(e).min() > 1.e-10
        left = strength*e*(singlet @ u[:4])**2
        right = strength*e*(singlet @ u[-4:])**2
        for d in ([0., 0., 1.], [1., 2., -3.]):
            row = mcd.analyze(model, b, direction=d)
            for key, ref in [('energy', e), ('f_length', left+right), ('df_length', left-right)]:
                assert_allclose(row[key][0], ref, rtol=0., atol=2.e-9)
                errors.append(float(np.max(abs(row[key][0]-ref))))
    return dict(name='argon', gpu=gpu, zeta_ev=float(zeta*nist.HARTREE2EV),
                max_error=max(errors), transitions=len(e)*6)


def _slope(s, t, targets, field=.1, *, refine=False):
    """Powder derivative at isolated singlets with spin-orbit coupling off."""
    z = np.zeros((3, s.mol.nao, s.mol.nao))
    model = mcd.from_adc(s, t, integrals=z, origin=(0., 0., 0.))
    hits = abs(model.energies[1:, None]-targets) < 1.e-7
    assert (hits.sum(axis=0) == 1).all()
    indices = hits.argmax(axis=0)

    def powder(b):
        r = mcd.analyze(model, b, angular_points=6, ninitial=1, temperature=4.)
        # All target levels remain isolated during finite differencing.
        shifted = abs(r['energy'][:, :, None]-targets) < 1.e-7
        assert (shifted.sum(axis=1) == 1).all() and (shifted.argmax(axis=1) == indices).all()
        return r['weights'] @ r['df_length'][:, indices]

    coarse = (powder(field)-powder(-field))/(2*field)
    if not refine:
        return coarse
    fine = (powder(field/2)-powder(-field/2))/field
    return (4.*fine-coarse)/3.


def archive(path, gpu=False):
    """Spin-free weak-field limit against author SOS data without energy shifts."""
    import zarr
    adcc, respondo = author_modules()
    from respondo.sos import sos_mcd_bterm
    raw = zarr.open_group(path, mode='r')
    ex = raw['excitation']
    keys = ('excitation_energy', 'excitation_energy_uncorrected',
            'transition_dipole_moment', 'transition_dipole_moment_s2s',
            'transition_magnetic_dipole_moment', 'transition_magnetic_moment_s2s')
    case = SimpleNamespace(**{k: ex[k][:] for k in keys})
    mf = tpa._water(adcc)
    assert abs(mf.e_tot-raw['reference_state/energy_scf'][()]) < 1.e-11
    n = len(case.excitation_energy_uncorrected)
    assert n == 65
    full = adc_ee.solve(mf, n, gpu=gpu)
    short = adc_ee.solve(mf, 5, gpu=gpu)
    triplet = adc_ee.solve(mf, 1, gpu=gpu, triplet=True)
    assert_allclose(full.E, case.excitation_energy_uncorrected, rtol=0, atol=1.e-9)
    targets = case.excitation_energy_uncorrected
    b = np.array([sos_mcd_bterm(case, k) for k in range(n)])
    slope = -2./3.*targets*b*(2*nist.BOHR_MAGNETON/nist.HARTREE2J)
    exact = _slope(full, triplet, targets, field=.01, refine=True)
    truncated = _slope(short, triplet, targets[:5], field=.01, refine=True)
    response = adc_mcd_b.analyze(short, origin=np.zeros(3)).df_length_per_tesla
    assert_allclose(exact, slope, rtol=0., atol=2.e-11)
    assert_allclose(exact[:5], response, rtol=0., atol=2.e-12)
    return dict(name='h2o_sto3g_adc2', n=n, gpu=gpu, respondo=respondo.__version__,
                full=exact[:5].tolist(), short=truncated.tolist(), archive=slope[:5].tolist(),
                error=float(max(abs(exact-slope))), first_error=float(max(abs(exact[:5]-slope[:5]))),
                lost=float(max(abs(truncated-slope[:5]))))


def augmented(gpu=False, n=3):
    """Unshifted water vertical absorption and MCD for a small root window."""
    mf = tpa._augmented()
    s, t = (adc_ee.solve(mf, n, triplet=w, gpu=gpu) for w in (False, True))
    model = mcd.from_adc(s, t, somf_device='gpu' if gpu else 'cpu')
    grid = np.linspace(6., 8., 2001)
    out = {}
    for b in (0., 5.):
        r = mcd.analyze(model, b, angular_points=26, temperature=300.)
        curve = mcd.spectrum(r, grid, fwhm_ev=.2)
        window = (r['energy_ev'] > 6.7) & (r['energy_ev'] < 7.2)
        out[str(b)] = dict(peak_ev=float(grid[curve['absorption'].argmax()]),
                           strength=float(np.sum(r['weights'] @ (window*r['f_length']))),
                           df=float(np.sum(r['weights'] @ (window*r['df_length']))),
                           max_mcd=float(np.max(abs(curve['mcd']))))
    return dict(name='water/aug-cc-pVDZ', gpu=gpu, roots=n,
                vertical_ev=float(s.E[0]*nist.HARTREE2EV),
                lowest_ev=float(model.energies[1]*nist.HARTREE2EV), fields=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--archive')
    parser.add_argument('--augmented', nargs='+', type=int, metavar='N')
    args = parser.parse_args()
    if args.archive:
        print(json.dumps(archive(args.archive, args.gpu)))
    elif args.augmented:
        for n in args.augmented:
            print(json.dumps(augmented(args.gpu, n)))
    else:
        for name in CASES:
            print(json.dumps(determinants(name, args.gpu)))
        print(json.dumps(argon(args.gpu)))


if __name__ == '__main__':
    main()
