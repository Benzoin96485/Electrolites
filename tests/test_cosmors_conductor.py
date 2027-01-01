"""Relaxed moving-segment derivatives using fresh gas and conductor SCFs."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import _eeq, cosmors as rs, cosmors_geometry as geo


HF = 'F 0 .11 0; H -.1 -.05 .92'
WATER = 'O 0 0 .13; H .18 .78 -.46; H .1 -.75 -.43'
RADICAL = 'N .02 0 .10; H 0 .80 -.5; H .05 -.79 -.47'


def reference(atoms, displacement=0., *, axis=(1, 1), xc=None, fit=False, gpu=False):
    mol = gto.M(atom=atoms, basis='sto-3g', spin=int(atoms == RADICAL), verbose=0)
    xyz = mol.atom_coords()
    xyz[axis] += displacement
    mol.set_geom_(xyz, unit='Bohr')
    mf = dft.KS(mol, xc=xc) if xc else scf.HF(mol)
    if xc:
        mf.grids.atom_grid = (30, 110)
        mf.grids.prune = None
        mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 1.e-9, 300
    return mf


def column(atoms, method, settings):
    source = reference(atoms, **method)
    out = geo.segment_response(source, level_shift=.1, **settings)
    assert out['response_residual'] < 1.e-9
    assert not hasattr(source, 'with_solvent')
    assert out['margins']['anchor'] > 0.
    assert out['margins']['ring'] > 0.
    if settings.get('cavity') == 'DROP':
        assert 0. < out['margins']['projection'] < np.inf
    d = out['derivatives']
    np.testing.assert_allclose(d['charge'].sum(axis=2), 0., atol=1.e-12)
    np.testing.assert_allclose(d['coords'].sum(axis=0),
                               np.repeat(nist.BOHR*np.eye(3)[:, None], len(d['area'][0, 0]), 1),
                               atol=1.e-11)
    for key in ('area', 'charge', 'e_diel'):
        np.testing.assert_allclose(d[key].sum(axis=0), 0., atol=1.e-7)

    def value(t):
        m = rs.segments(reference(atoms, t, **method), **settings)
        np.testing.assert_array_equal(m.atom, out['segments'].atom)
        return dict({k: getattr(m, k) for k in d}, e_conductor=m.e_conductor,
                    correction=m.scf['energy_correction'])

    h = .0005
    p, n, pp, nn = [value(k*h) for k in (1., -1., 2., -2.)]
    for k, v in dict(d, correction=out['correction_gradient'],
                     e_conductor=out['e_conductor_gradient']).items():
        fd = (8.*(p[k]-n[k])-pp[k]+nn[k])/(12.*h)
        tol = 2.e-7 if k == 'charge' else 1.e-7 if k in ('e_conductor', 'e_diel') else 1.e-8
        np.testing.assert_allclose(v[1, 1], fd, atol=tol, rtol=0., err_msg=k)
    return out


@pytest.mark.parametrize('atoms,method,options', [
    (WATER, {}, {}),
    (WATER, {}, dict(cavity='DROP', lebedev_order=11, point_potential=False)),
    (RADICAL, {}, dict(lebedev_order=11, point_potential=False, volume_origin='zero')),
    (WATER, dict(xc=rs.XC, fit=True), dict(lebedev_order=11)),
    (RADICAL, dict(xc='pbe'), dict(lebedev_order=11, area_cutoff=.005, width_table='jcp2005')),
])
def test_response_column(atoms, method, options):
    out = column(atoms, method, options)
    if not options:
        grid = out['segments'].scf['conductor'].with_solvent._host
        assert grid['ng'] == (194, 110, 110)
    if options.get('volume_origin') == 'zero':
        assert abs(out['derivatives']['volume'].sum(axis=0)).max() > 1.e-4
    else:
        assert abs(out['derivatives']['volume'].sum(axis=0)).max() < 1.e-10


@pytest.mark.parametrize('pars', ['24a', 'orca7'])
def test_relaxed_mixture(pars):
    opts = dict(lebedev_order=11, parameters=pars)
    if pars == 'orca7':
        opts.update(volume_origin='zero', rings=0, width_table='jcp2005', area_cutoff=.005)
    atoms = [HF, WATER]
    responses = [geo.segment_response(reference(a), **opts) for a in atoms]
    ms = [r['segments'] for r in responses]
    # With the ORCA control a water descriptor crosses a grid line at
    # the larger displacement. Explicitly verify all cell labels below.
    steps = [1.e-4, 1.e-5 if pars == 'orca7' else 1.e-4]
    changes = [[rs.segments(reference(a, move, axis=(1, 1+j)), **opts)
                for move in (steps[j], -steps[j])] for j, a in enumerate(atoms)]
    for step in (.001, None):
        g = geo.gsolv_geometry(*responses, step=step)
        y = geo.activity_geometry(responses, [.3, .7], step=step)
        assert g['dgsolv'] == pytest.approx(rs.gsolv(*ms, step=step)['dgsolv'], abs=1.e-11)
        np.testing.assert_allclose(y['ln_gamma'], rs.ln_gamma(ms, [.3, .7], step=step),
                                   atol=1.e-11)
        if pars == 'orca7':
            assert g['molar_volume'] == rs.WATER
        for j, changed in enumerate(changes):
            h = steps[j]
            if step is not None:
                cells = ms[j]._cells(step)[1]
                for m in changed:
                    np.testing.assert_array_equal(cells, m._cells(step)[1])
            pairs = [ms[:j]+[m]+ms[j+1:] for m in changed]
            p, n = [rs.gsolv(*pair, step=step) for pair in pairs]
            for key, v in dict(g['term_gradients'], dgsolv=g['gradient']).items():
                fd = (p[key]-n[key])/(2.*h)
                tol = 4.e-6 if key in ('dgsolv', 'dielectric') else 1.e-6
                assert v[j][1, 1+j] == pytest.approx(fd, abs=tol), key
            p, n = [rs.ln_gamma(pair, [.3, .7], step=step) for pair in pairs]
            np.testing.assert_allclose(y['gradient'][j][:, 1, 1+j], (p-n)/(2.*h), atol=5.e-7)
            if pars == '24a':
                np.testing.assert_allclose(g['gradient'][j].sum(axis=0), 0., atol=1.e-9)
                np.testing.assert_allclose(y['gradient'][j].sum(axis=1), 0., atol=1.e-10)


def test_screening_and_ring_boundaries():
    mf = reference(WATER)
    s = rs.segments(mf, lebedev_order=11)
    threshold = s.area.min()
    # One copy lies just below the cutoff, the other just above. Rejected
    # anchors must be checked even when the retained points look regular.
    for scale in (1., 1.+1.e-8, 1.-1.e-8):
        with pytest.raises(ValueError, match='area cutoff'):
            geo.segment_response(mf, lebedev_order=11, area_cutoff=threshold*scale)
    d = 1.3*(_eeq.COVALENT[0]+_eeq.COVALENT[8])
    gas = scf.RHF(gto.M(atom=[('H', (0., 0., 0.)), ('F', (0., 0., d))],
                        basis='sto-3g', unit='Bohr', verbose=0))
    with pytest.raises(ValueError, match='ring graph'):
        geo.segment_response(gas)
    assert geo.segment_response(gas, rings=0, lebedev_order=11)['margins']['ring'] == np.inf


def test_reference_validation():
    with pytest.raises(TypeError, match='segment_response'):
        geo.gsolv_geometry(None, None)
    with pytest.raises(ValueError, match='tolerance'):
        geo.segment_response(reference(WATER), max_cycle=0)
    with pytest.raises(ValueError, match='neutral'):
        geo.segment_response(scf.RHF(gto.M(atom='H 0 0 0', charge=-1, verbose=0)))
    with pytest.raises(NotImplementedError, match='RHF'):
        geo.segment_response(scf.ROHF(reference(RADICAL).mol))
    with pytest.raises(NotImplementedError, match='small_rho_cutoff'):
        geo.segment_response(reference(WATER, xc='pbe').set(small_rho_cutoff=1.e-5))
    mf = reference(WATER).run()
    mf.mo_energy[0] -= .2
    with pytest.raises(ValueError, match='stale'):
        geo.segment_response(mf, lebedev_order=11)
