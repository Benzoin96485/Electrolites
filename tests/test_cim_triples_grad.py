"""CCSD(T) center projections and denominator response in canonical CIM."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto
from scipy.linalg import block_diag

from benchmarks.cim_grad import CHAIN, RADICAL, WATER, _scf, _selection
from electrolites import _ucim_cc
from electrolites._cim_cc_triples import triples
from electrolites.cim import CIM
from electrolites.dlpno import reverse as ad
from electrolites.ucim import UCIM


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _skew(t):
    x = t-t.swapaxes(0, 1)
    return x-x.swapaxes(2, 3)


@pytest.mark.parametrize('degenerate', [False, True])
def test_offdiagonal_denominator_and_numerator_sources(degenerate):
    """Independently rediagonalize each perturbed operator. Carry the
    orbital transformations into both numerator terms and the projector.
    """
    rng = np.random.default_rng(271)

    def sym(n, scale=.2):
        a = scale*rng.normal(size=(n, n))
        return a+a.T

    no = 3, 2
    nv = 3, 4
    job = SimpleNamespace(central=np.array([True, False, False, True, False]),
                          nocc=no, max_memory=4000)
    r = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in no]
    # At degeneracy there are nonconserving zero denominators as well
    # (three beta holes of energy .5, three alpha virtuals of energy .5).
    fo = [np.diag([-1.1, -1.1 if degenerate else -.73, -.27]), np.diag([.5, .28])]
    fv = [np.diag([.5, .5, .5] if degenerate else [.2, .6, .8]), np.diag([.72, 1., 1.2, 1.47])]
    b = [np.stack([sym(o+v) for _ in range(6)], axis=2) for o, v in zip(no, nv)]
    t1 = [.1*rng.normal(size=(o, v)) for o, v in zip(no, nv)]
    t2 = {(s, u): .05*rng.normal(size=(no[s], no[u], nv[s], nv[u]))
          for s, u in [(0, 0), (0, 1), (1, 1)]}
    for s in range(2):
        t2[s, s] = _skew(t2[s, s])
    inputs = fo+fv+b+t1+list(t2.values())
    variables = list(map(ad.Variable, inputs))
    value = triples(np, job, variables[4:6], variables[:2], variables[2:4], r,
                    variables[6:8], dict(zip(t2, variables[8:])))
    bars = ad.gradients(value, variables)

    def evaluate(h, direction):
        vals = [x+h*y for x, y in zip(inputs, direction)]
        occ, vir, job.eps, job.rotation = [], [], [], []
        factors, a, d = [], [], {}
        for s in range(2):
            eo, u = np.linalg.eigh(vals[s])
            ev, v = np.linalg.eigh(vals[2+s])
            occ.append(u)
            vir.append(v)
            job.eps.append(np.r_[eo, ev])
            job.rotation.append(r[s] @ u)
            c = block_diag(u, v)
            factors.append(np.einsum('pqP,pi,qj->ijP', vals[4+s], c, c))
            a.append(u.T @ vals[6+s] @ v)
        for (s, u), t in zip(t2, vals[8:]):
            d[s, u] = np.einsum('ijab,ip,jq,ar,bs->pqrs', t, occ[s], occ[u], vir[s], vir[u])
        shares = _ucim_cc.triples(job, np, factors, a, d)
        return shares[job.central].sum()

    for indices in ([0, 1], [2, 3], [4, 5], [6, 7], [8, 9, 10]):
        direction = [np.zeros_like(x) for x in inputs]
        for i in indices:
            if i < 4:
                direction[i] = sym(len(inputs[i]))
                np.fill_diagonal(direction[i], 0.)
            elif i < 6:
                direction[i] = np.stack([sym(len(inputs[i])) for _ in range(6)], axis=2)
            else:
                delta = .2*rng.normal(size=inputs[i].shape)
                direction[i] = _skew(delta) if i in (8, 10) else delta
        estimate = sum((g*d).sum() for g, d in zip(bars, direction))
        assert abs(estimate) > 1e-8
        assert abs(value.v-evaluate(0., direction)) < 1e-12
        for h in (2e-5, 1e-5):
            fd = (evaluate(h, direction)-evaluate(-h, direction))/(2*h)
            assert abs(fd-estimate) < 2e-8


@pytest.fixture(scope='module', params=[False, True], ids=['rhf', 'uhf'])
def chain(request):
    spin = int(request.param)
    cls = UCIM if spin else CIM
    atom = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2' if spin else CHAIN
    mf = _scf(gto.M(atom=atom, spin=spin, basis='6-31g', verbose=0), False)
    kw = dict(distance=1.95, virtual_threshold=.075, auxbasis='cc-pvdz-ri')
    model = cls(mf, 'ccsd(t)', **kw)
    return model, kw, model.response()


def test_center_triples_directional_difference(chain):
    model, kw, r = chain
    mf = model.mf
    parent = type(model)(mf, 'ccsd', **kw).response()
    dt = r.gradient()-parent.gradient()
    assert abs(r.diagnostics['triples_error']) < 1e-10
    assert abs(r.result.parts['average']) > 1e-7
    assert any(len(x.central) < len(x.orbitals) for x in model.clusters)
    for info, values in zip(r.diagnostics['cc_clusters'], r.result.cluster_energies, strict=True):
        assert abs(info['triples']-values['t']) < 1e-10
    selected = _selection(model, model)
    rng = np.random.default_rng(131)
    xyz = rng.normal(size=dt.shape)
    xyz /= np.linalg.norm(xyz)
    assert abs((dt*xyz).sum()) > 1e-9

    def both(h):
        mol = mf.mol.set_geom_(mf.mol.atom_coords()+h*xyz, unit='bohr', inplace=False)
        moved = _scf(mol, False, mf.make_rdm1())
        other = type(model)(moved, model.method, **kw)
        other.conv_tol = other.conv_tol_normt = 1e-12
        result = other.kernel()
        assert _selection(model, other) == selected
        return np.array([result.e_tot, result.parts['t']])

    for h in (2e-4, 1e-4):
        total, term = (both(h)-both(-h))/(2*h)
        assert abs(total-(r.gradient()*xyz).sum()) < 1e-7
        assert abs(term-(dt*xyz).sum()) < 5e-10


@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
def test_device_central_triples(chain):
    model, kw, r = chain
    device = type(model)(model.mf.to_gpu(), model.method, **kw).response()
    assert device.diagnostics['backend'] == 'cupy'
    assert abs(device.diagnostics['triples_error']) < 1e-9
    np.testing.assert_allclose(r.gradient(), device.gradient(), atol=4e-9, rtol=0.)
    np.testing.assert_allclose(r.make_rdm1(), device.make_rdm1(), atol=4e-9, rtol=0.)


@pytest.mark.parametrize('spin', [0, 1])
def test_frozen_complete_domain_and_relaxed_term(spin):
    from pyscf import cc
    atom = RADICAL if spin else WATER
    mf = _scf(gto.M(atom=atom, spin=spin, basis='6-31g', verbose=0), False)
    cls = UCIM if spin else CIM
    kw = dict(threshold=0., integrals='exact', frozen=1)
    r = cls(mf, 'ccsd(t)', **kw).response()
    sd = cls(mf, 'ccsd', **kw).response()
    ref = cc.CCSD(mf, frozen=1).run(conv_tol=1e-13, conv_tol_normt=1e-11,
                                    diis=False, max_cycle=180)
    assert ref.converged
    assert abs(ref.ccsd_t()-r.result.parts['t']) < 2e-10
    assert np.max(abs(r.gradient().sum(axis=0))) < 1e-9
    assert np.max(abs(r.dip_moment(unit='AU')-sd.dip_moment(unit='AU'))) > 1e-6
    v = mf.mol.intor('int1e_r')[2]
    if spin:
        v = np.stack((v, -v))

    def energy(h):
        moved = _scf(mf.mol, False, mf.make_rdm1(), h*v)
        cc0 = cc.CCSD(moved, frozen=1).run(conv_tol=1e-13, conv_tol_normt=1e-11,
                                             diis=False, max_cycle=180)
        assert cc0.converged
        return cc0.ccsd_t()

    h = 4e-5
    fd = (energy(h)-energy(-h))/(2*h)
    assert abs(fd-((r.make_rdm1()-sd.make_rdm1())*v).sum()) < 8e-9


def test_vanishing_triples():
    mf = _scf(gto.M(atom='H 0 0 0; H .1 0 1.', basis='6-31g', verbose=0), False)
    for cls, ref in ((CIM, mf), (UCIM, mf.to_uhf())):
        x = cls(ref, 'ccsd(t)', threshold=0., integrals='exact').response()
        y = cls(ref, 'ccsd', threshold=0., integrals='exact').response()
        assert x.result.parts['t'] == 0. and x.diagnostics['triples_error'] == 0.
        np.testing.assert_allclose(x.gradient(), y.gradient(), atol=2e-11, rtol=0.)
        np.testing.assert_allclose(x.make_rdm1(), y.make_rdm1(), atol=2e-11, rtol=0.)


def test_reject_cancelling_errors(monkeypatch):
    """A correct total cannot hide a misassignment of central triples."""
    mf = _scf(gto.M(atom=CHAIN, basis='6-31g', verbose=0), False)
    kernel = CIM.kernel

    def misassign(model):
        result = kernel(model)
        result.cluster_energies[0]['t'] += 1e-7
        result.cluster_energies[1]['t'] -= 1e-7
        return result

    monkeypatch.setattr(CIM, 'kernel', misassign)
    with pytest.raises(RuntimeError, match=r'central \(T\)'):
        CIM(mf, 'ccsd(t)', distance=1.95, virtual_threshold=.075).response()


def test_closed_shell_limit():
    mf = _scf(gto.M(atom=WATER, basis='6-31g', verbose=0), False)
    kw = dict(threshold=0., frozen=1, integrals='exact')
    r = CIM(mf, 'ccsd(t)', **kw).response()
    u = UCIM(mf.to_uhf(), 'uccsd(t)', **kw).response()
    assert abs(r.result.parts['t']) > 1e-5
    assert abs(u.result.parts['t']-r.result.parts['t']) < 1e-11
    np.testing.assert_allclose(r.gradient(), u.gradient(), atol=4e-9, rtol=0.)
    for spin in u.make_rdm1():
        np.testing.assert_allclose(spin*2, r.make_rdm1(), atol=4e-9, rtol=0.)
