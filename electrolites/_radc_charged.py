"""Spin components of the fixed-orbital closed-shell ADC(2) density.

The two doublet members have interchanged alpha and beta densities.
The electron-removal expression below also gives electron attachment
in the particle-hole dual. See docs/M3_RADC_CHARGED.md for conventions.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.adc import radc_ip_cvs

from ._population import host
from .uadc_population import State as _SpinState


@dataclass(frozen=True)
class ChargedState(_SpinState):
    """IP, EA or CVS-IP root or complete spatial group.

    component names the *electron* spin that was removed or added.
    'average' averages the state densities over both doublet members
    and sums their spectral intensities. For a single spatial root the
    two dyson rows then denote two separate spin channels.
    """
    component: str = 'average'

    def analyze(self, **kwargs):
        """Include the doublet convention with the atom-resolved results."""
        return dict(super().analyze(**kwargs), component=self.component)


def _full_vectors(es, indices, xp):
    """Undo the CPU PySCF IP-CVS cc, cv and vc packing in the active MOs."""
    u = xp.asarray(es.U[:, list(indices)])
    if not isinstance(es, radc_ip_cvs.RADCIPCVS):
        return u
    c, o, v, roots = es.ncvs, es._nocc, es._nvir, len(indices)
    size_cc, size_cv = v*c*c, v*c*(o-c)
    if not 1 <= c <= o or len(u) != c + size_cc + 2*size_cv:
        raise ValueError('invalid PySCF IP-CVS vector layout')
    result = xp.zeros((o + v*o*o, roots))
    result[:c] = u[:c]
    d = result[o:].reshape(v, o, o, roots)
    start = c
    for block in (d[:, :c, :c], d[:, :c, c:], d[:, c:, :c]):
        n = block.size // roots
        block[:] = u[start:start+n].reshape(block.shape)
        start += n
    return result


def _orthogonal(es, group, xp):
    """Symmetric metric orthonormalization, shared by U and X.

    A nonsymmetric solver can deliver individually normalized but
    mutually nonorthogonal vectors of a repeated eigenvalue. The
    projector uses the inverse Gram matrix, not the raw outer sum.
    """
    v = _full_vectors(es, group, xp)
    n, m = es._nocc, es._nvir
    if es.method_type == 'ea':
        n, m = m, n
    d = v[n:].reshape(m, n, n, len(group))
    g = v[:n].T @ v[:n] + v[n:].T @ (2*d-d.swapaxes(1, 2)).reshape(v[n:].shape)
    if not bool(xp.allclose(g.diagonal(), 1., rtol=0., atol=1.e-7)):
        raise ValueError('charged ADC eigenvectors must have unit restricted norm')
    x = xp.asarray(es.X[:, list(group)])
    if len(group) == 1:
        return v, x
    w, q = xp.linalg.eigh(.5 * (g+g.T))
    if not float(w[0]) > 1.e-8 * float(w[-1]):
        raise ValueError('linearly dependent vectors in a degenerate ADC group')
    inverse = (q / xp.sqrt(w)) @ q.T
    return v @ inverse, x @ inverse


def _density_operator(es, reference, xp):
    """Return the alpha-removal or alpha-addition OPDM action.

    Orders SS/SD/DD are 2/1/0. Use a spatial opposite-spin amplitude
    and its like-spin antisymmetrization without assembling spin ERIs,
    a full 3h2p tensor, or separate unrestricted ground amplitudes.
    """
    ea = es.method_type == 'ea'
    no = es._nocc
    t = xp.asarray(es.t2[0])
    singles = xp.asarray(es.t1[0])
    loss = xp.eye(no) - reference[:no, :no]
    gain = reference[no:, no:]
    if ea:
        t = t.transpose(2, 3, 0, 1)
        singles = -singles.T
        loss, gain = gain, loss
    same = t - t.swapaxes(2, 3)
    n, m = singles.shape
    eye = xp.eye(n)
    contract = xp.einsum

    def density(vector):
        u, d = vector[:n], vector[n:].reshape(m, n, n)
        if ea:
            # EA has the new particle in the first slot of the pair.
            d = -d.swapaxes(1, 2)
        f = d - d.swapaxes(1, 2)
        weight = u @ u
        # Pauli blocking of T2 by the single hole in the alpha block.
        b = contract('i,ijab->jab', u, t)
        a = b - b.swapaxes(1, 2)
        lost = xp.outer(loss @ u, u)
        oo = eye - weight*loss
        oa = oo - xp.outer(u, u) + .5*(lost+lost.T)
        oa += .5*contract('iab,jab->ij', a, a)
        oa -= contract('ati,atj->ij', d, d) + contract('ati,atj->ij', f, f)
        ob = oo + contract('iab,jab->ij', b, b) - contract('ait,ajt->ij', d, d)

        vv = weight*gain
        va = vv + .5*contract('aij,bij->ab', f, f)
        va -= contract('jac,jbc->ab', a, a) + contract('jac,jbc->ab', b, b)
        vb = vv + contract('aij,bij->ab', d, d) - contract('jca,jcb->ab', b, b)

        # First-order singles-doubles coupling and second-order T1.
        mixed = contract('ain,n->ia', d, u)
        like = contract('ain,n->ia', f, u)
        blocked = contract('cgh,ghac->a', d-2*d.swapaxes(1, 2), t)
        xa = weight*singles + like + xp.outer(u, blocked-u @ singles)
        xa += contract('hc,ihac->ia', like, same) + contract('hc,ihac->ia', mixed, t)
        xb = weight*singles + mixed
        xb += contract('hc,ihac->ia', mixed, same) + contract('hc,ihac->ia', like, t)

        out = xp.empty((2, n+m, n+m))
        out[:, :n, :n] = xp.stack((oa, ob))
        out[:, n:, n:] = xp.stack((va, vb))
        out[:, :n, n:] = xp.stack((xa, xb))
        out[:, n:, :n] = out[:, :n, n:].swapaxes(1, 2)
        if ea:
            # A hole density becomes the complement in electron space.
            out = xp.eye(n+m) - xp.roll(out, (no, no), axis=(1, 2))
        return out

    return density


def states(adc, es, xp, reference, groups, component):
    """Group averages of fixed-orbital states and sums of Dyson projectors."""
    if component is None:
        component = 'average'
    if not isinstance(component, str) or component not in ('average', 'alpha', 'beta'):
        raise ValueError("component must be 'average', 'alpha' or 'beta'")
    cvs = hasattr(es, 'cvs_core_orbitals') or isinstance(es, radc_ip_cvs.RADCIPCVS)
    label = ('CVS-' if cvs else '') + es.method_type.upper() + '-ADC(2)'
    mol = es.mol.copy()
    c = xp.asarray(es.mo_coeff)
    s = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    mask = ~adc.get_frozen_mask() & (adc.mo_occ > 0)
    core = xp.asarray(es.mo_coeff_hf[:, mask])
    frozen = core @ core.T
    ground = xp.stack([frozen + c @ reference @ c.T]*2)
    if not bool(xp.allclose(xp.einsum('spq,pq->s', ground, s), mol.nelectron/2,
                            atol=1.e-7, rtol=0.)):
        raise ValueError('inconsistent ADC ground electron counts')
    offset = float(adc.scf_energy) + float(es.e_corr)
    if not np.isfinite(offset):
        raise ValueError('nonfinite ADC reference energy')
    evaluate = _density_operator(es, reference, xp)
    delta = -1 if es.method_type == 'ip' else 1
    result = []
    for group in groups:
        vectors, amplitudes = _orthogonal(es, group, xp)
        dm = sum(evaluate(v) for v in vectors.T) / len(group)
        excited = frozen + c @ dm @ c.T
        counts = host(xp.einsum('spq,pq->s', excited-ground, s))
        if not np.allclose(counts, (delta, 0.), atol=1.e-7, rtol=0.):
            raise ValueError('inconsistent charged ADC spin counts')
        x = c @ amplitudes
        dyson = xp.stack((x, xp.zeros_like(x)))
        if component == 'average':
            excited = xp.stack([excited.mean(axis=0)]*2)
            dyson[1] = x
            counts[:] = counts.mean()
        elif component == 'beta':
            excited, dyson, counts = excited[::-1], dyson[::-1], counts[::-1]
        spectral = dyson @ dyson.swapaxes(1, 2)
        pole = float((amplitudes**2).sum()) * (2 if component == 'average' else 1)
        if not np.isclose(float(xp.einsum('spq,pq->', spectral, s)), pole,
                          atol=1.e-8, rtol=1.e-7):
            raise ValueError('inconsistent charged ADC Dyson norm')
        omega = float(es.E[list(group)].mean())
        result.append(ChargedState(mol, group, label, offset+omega, omega, ground, excited,
                                   tuple(map(float, counts)), pole_strength=pole,
                                   dyson=dyson[:, :, 0] if len(group) == 1 else None,
                                   dyson_density=spectral, component=component))
    return tuple(result)
