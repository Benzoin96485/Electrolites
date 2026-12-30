"""Independent spin-orbital and cluster-level controls for the CIM partition."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import df, gto, scf

from electrolites import cim
from electrolites.cc_triples import Factors


def _random(seed=194):
    rng = np.random.default_rng(seed)
    no, nv = 3, 4
    eps = np.array([-1.3, -.8, -.63, .05, .16, .24, .39])
    u = np.linalg.qr(rng.normal(size=(no, no)))[0]
    b = rng.normal(scale=.07, size=(no+nv, no+nv, 9))
    t1 = rng.normal(scale=.03, size=(no, nv))
    t2 = rng.normal(scale=.04, size=(no, no, nv, nv))
    return eps, u, b+b.transpose(1, 0, 2), t1, t2+t2.transpose(1, 0, 3, 2)


def _spin_antisym(z):
    """Expand opposite-spin spatial elements and exchange the ket indices."""
    p, q, r, s = np.ogrid[tuple(slice(2*n) for n in z.shape)]
    direct = z[p//2, q//2, r//2, s//2]*((p-r) % 2 == 0)*((q-s) % 2 == 0)
    return direct-direct.swapaxes(2, 3)


def test_triples_spatial_shares_against_spin_orbitals():
    """The spin-orbital (T) expression, JCP 98, 8718 (1993). Build all
    6-index tensors, with no use of the production permutations or weights."""
    eps, u, b, t1, t2 = _random()
    no = len(u)
    g = _spin_antisym(np.einsum('prx,qsx->pqrs', b, b))
    o, v = slice(0, 2*no), slice(2*no, None)
    singles = np.kron(t1, np.eye(2))
    doubles = _spin_antisym(t2)
    w = np.einsum('jkae,iecb->ijkabc', doubles, g[o, v, v, v])
    w -= np.einsum('imbc,jkma->ijkabc', doubles, g[o, o, o, v])
    z = np.einsum('ia,jkbc->ijkabc', singles, g[o, o, v, v])

    def cyclic(t):
        t = t+t.transpose(1, 2, 0, 3, 4, 5)+t.transpose(2, 0, 1, 3, 4, 5)
        return t+t.transpose(0, 1, 2, 4, 5, 3)+t.transpose(0, 1, 2, 5, 3, 4)

    eo, ev = np.repeat(eps[:no], 2), np.repeat(eps[no:], 2)
    gap = eo[:, None]-ev
    den = (gap[:, None, None, :, None, None]+gap[None, :, None, None, :, None]
           +gap[None, None, :, None, None, :])
    r = np.kron(u, np.eye(2))
    left = r @ (cyclic(w)/den).reshape(2*no, -1)
    right = r @ cyclic(w+z).reshape(2*no, -1)
    expected = (left*right).reshape(no, -1).sum(axis=1)/36
    f = Factors([eps], [b], [no])
    got = cim._triples_share(SimpleNamespace(max_memory=4000), f, t1, t2, u)
    assert np.ptp(expected) > 1e-7
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('cc', [False, True])
def test_spin_pair_rotation(cc):
    eps, u, b, t1, t2 = _random()
    no = len(u)
    ov, eo, ev = b[:no, no:], eps[:no], eps[no:]
    k = np.einsum('iaP,jbP->ijab', ov, ov)
    if cc:
        tau = t2+np.einsum('ia,jb->ijab', t1, t1)
    else:
        tau = k/(eo[:, None, None, None]+eo[None, :, None, None]-ev[:, None]-ev)
        t1 = t2 = None
    r = np.kron(u, np.eye(2))
    left, right = [np.einsum('ip,jq,pqab->ijab', r, r, _spin_antisym(x)) for x in (k, tau)]
    expected = (.25*(left*right).sum(axis=(2, 3))).reshape(no, 2, no, 2).sum(axis=(1, 3))
    pairs = cim._pair_energies(np, ov, eps, u, t1, t2)
    shares = cim._doubles_share(np, ov, eps, u, t1, t2)
    np.testing.assert_allclose(pairs, expected, atol=1e-15, rtol=1e-12)
    np.testing.assert_allclose(shares, expected.sum(axis=1), atol=1e-15, rtol=1e-12)


@pytest.fixture(scope='module')
def helium():
    # Pair (+x,-x) appears in three central domains. The two on y are
    # identical, the one on z includes a sixth atom.
    xyz = [(1.8, 0, 0), (-1.8, 0, 0), (0, 1.2, 0), (0, -1.2, 0),
           (0, 0, 1.3), (0, 0, 3.)]
    mol = gto.M(atom=[('He', x) for x in xyz], basis='6-31g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13)


def _literal_mp2(x):
    """Rebuild each unmerged MP2 problem with PySCF's AO2MO DF driver.
    No Job, Cluster, production factors, or production membership arrays."""
    distance = np.linalg.norm(x.centroids[:, None]-x.centroids[None], axis=2)
    mf = x.mf
    occ, vir = x.orb.C_lmo, mf.mo_coeff[:, x.nocc:]
    fock = mf.get_fock()
    ev = np.diag(vir.T @ fock @ vir)
    fitted = df.DF(mf.mol, x.aux)
    central, samples = 0., {}
    for center, row in enumerate(distance):
        nodes = np.where(row <= x.distance)[0]
        local = occ[:, nodes]
        eo, u = np.linalg.eigh(local.T @ fock @ local)
        can = local @ u
        k = fitted.ao2mo((can, vir, can, vir), compact=False)
        k = k.reshape(len(nodes), len(ev), len(nodes), len(ev)).transpose(0, 2, 1, 3)
        t = k/(eo[:, None, None, None]+eo[None, :, None, None]-ev[:, None]-ev)
        k, t = (np.einsum('ip,jq,pqab->ijab', u, u, y) for y in (k, t))
        e = np.sum(t*(2*k-k.swapaxes(2, 3)), axis=(2, 3))
        central += e[nodes == center].sum()
        for ii, i in enumerate(nodes):
            for jj, j in enumerate(nodes):
                if i < j and x.distance < distance[i, j] <= 2*x.distance:
                    samples.setdefault((i, j), []).append(e[ii, jj]+e[jj, ii])
    return central, samples


def test_average_multiplicity_and_exact_domains(helium):
    x = cim.CIM(helium, auxbasis='cc-pvdz-ri', distance=2.5)
    estimated = x.kernel()
    central, samples = _literal_mp2(x)
    assert len(x.clusters) < 6
    assert samples and any(len(v) == 3 and np.ptp(v) > 1e-14 for v in samples.values())
    assert estimated.outside_pairs.keys() == samples.keys()
    for key, values in samples.items():
        average, count = estimated.outside_pairs[key]
        assert count == len(values)
        assert abs(average-np.mean(values)) < 1e-12
    assert abs(estimated.parts['mp2']-central) < 1e-11
    assert abs(estimated.e_corr-central-sum(np.mean(v) for v in samples.values())) < 1e-11
    unmerged = cim.CIM(helium, auxbasis=x.aux, distance=x.distance, merge=False).kernel()
    assert len(unmerged.clusters) == 6
    assert abs(unmerged.e_corr-estimated.e_corr) < 1e-12
    assert all(unmerged.outside_pairs[k][1] == len(v) for k, v in samples.items())
    omitted = cim.CIM(helium, auxbasis=x.aux, distance=x.distance, distant='none').kernel()
    assert abs(omitted.e_corr-central) < 1e-11
    assert not omitted.outside_pairs


def test_distance_doi_and_full_virtual_default(helium):
    default = cim.CIM(helium).build()
    assert default.distance == 5.5 and default.distant == 'average'
    assert default.doi_threshold is None and default.doi is None
    explicit = cim.CIM(helium, distance=.001).build()
    assert len(explicit.clusters) == 6
    assert all(j.c.shape[1]-j.nocc == 6 for j in explicit.jobs())
    assert not explicit.kernel().outside_pairs
    doi = cim.CIM(helium, doi_threshold=.001).build()
    assert doi.distance is None and doi.distant == 'dipole'
    assert np.array_equal(doi.near, ((doi.doi > .001) | np.eye(6, dtype=bool)))
    assert np.array_equal(doi.near, cim.CIM(helium, threshold=.001).build().near)
    assert not np.array_equal(doi.near, explicit.near)


def test_rejects_nonreal_and_missing_lmo(helium):
    coeff = helium.mo_coeff[:, :6]
    for lmo in [coeff.astype(complex)+.1j, np.full_like(coeff, np.nan), coeff[:, :-1]]:
        with pytest.raises(ValueError, match='c_lmo'):
            cim.CIM(helium, c_lmo=lmo).build()
    with pytest.raises(ValueError, match='virtual'):
        cim.CIM(helium, virtual_threshold=1.e6).jobs()
    with pytest.raises(ValueError, match='ao_cut'):
        cim.CIM(helium, ao_cut=1.e6).jobs()
