"""Independent full-determinant and finite-field controls for higher-order FIC-NEVPT.

    python -m benchmarks.fic_nevpt_field

Small systems only. The determinant representation supplies the Hamiltonian,
Dyall operator and one-body operators without the production symbolic tables.
"""
import json

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scipy.linalg import eig

from electrolites import mrpt2_ref
from electrolites.fic_nevpt import fic_nevpt

BEH2 = 'Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
H2O = 'O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45'
NH2 = 'N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45'


def reference(atom=BEH2, ncas=2, ne=2, spin=0, charge=0, roots=1):
    """Small spin-checked CASCI references for the determinant controls."""
    m = gto.M(atom=atom, basis='sto-3g', spin=spin, charge=charge, verbose=0)
    mf = scf.ROHF(m).run(conv_tol=1.e-12)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    mc = mcscf.CASCI(mf, ncas, ne)
    # fix_spin_ forces a Davidson solve even in these tiny spaces. Use
    # the full CAS matrix and select singlets explicitly since the first
    # excited M_S=0 state in the water (4,3) test is a triplet.
    if spin == 0:
        mc.fcisolver = fci.direct_spin0.FCISolver(m)
    mc.fcisolver.nroots = roots
    mc.fcisolver.conv_tol = 1.e-13
    mc.kernel()
    vectors = [mc.ci] if roots == 1 else mc.ci
    if len(vectors) != roots or not np.all(mc.converged):
        raise RuntimeError('unconverged or incomplete CASCI reference')
    for vector in vectors:
        ss = fci.spin_op.spin_square0(vector, ncas, mc.nelecas)[0]
        if abs(ss-.5*spin*(.5*spin+1)) > 1.e-9:
            raise RuntimeError(f'wrong CASCI spin, <S^2> = {ss}')
    return mc


def _blocks(ref, basis):
    sp = ref.full_space()
    t = np.vstack((ref.c0.ravel(), basis))
    h = t @ sp.apply_2e(ref.h1, ref.eri, t.reshape(-1, sp.na, sp.nb)).reshape(t.shape).T
    np.testing.assert_allclose(h.T, h, rtol=0., atol=1.e-11)
    d = basis @ ref.h0_dyall(basis)[0].T
    np.testing.assert_allclose(d.T, d, rtol=0., atol=1.e-11)
    h0 = h[0, 0]
    return h0+ref.efrozen+ref.enuc, h - h0*np.eye(len(t)), d


def _point(h, d, z, normalized):
    """Direct eigenpair or linear solve, independent of any amplitude series."""
    if normalized:
        k = z*h
        k[1:, 1:] += (1.-z)*d
        w, u = eig(k)
        target = np.argmin(abs(w))
        if abs(u[0, target]) < .8 or np.argmax(abs(u[0])) != target:
            raise ArithmeticError('contour does not isolate the reference branch')
        return w[target], u[1:, target]/u[0, target]
    x = np.linalg.solve((1.-z)*d + z*h[1:, 1:], -z*h[1:, 0])
    return z*h[0, 1:] @ x, x


def _coefficients(samples, radius, order):
    # Analytic continuation uses transpose, without complex conjugation.
    values = np.fft.fft(samples, axis=0)[:order+1] / len(samples)
    scale = radius ** np.arange(order+1)
    values = values / scale.reshape((-1,) + (1,)*(values.ndim-1))
    if abs(values.imag).max() > 1.e-9:
        raise ArithmeticError('unresolved complex contour')
    return values.real


class Determinants:
    def __init__(self, mc, r, *, thresh=1.e-6, radius=.4, npoint=32):
        self.r, self.mc = r, mc
        self.radius = radius
        self.z = radius * np.exp(2j*np.pi*np.arange(npoint)/npoint)
        self.ref = self._field(mc.get_hcore())
        blocks = []
        for raw in self.ref.vectors().values():
            if len(raw):
                # An inverse square root of raw @ raw.T amplifies
                # roundoff for weak but retained water (4,4) directions.
                # Use the same overlap cutoff on squared singular values.
                _, s, vt = np.linalg.svd(raw, full_matrices=False)
                blocks.append(vt[s*s > thresh])
        self.b = np.concatenate(blocks)
        if len(self.b) != r.dimension:
            raise ArithmeticError('inconsistent retained dimension')
        np.testing.assert_allclose(self.b @ self.b.T, np.eye(len(self.b)), atol=1.e-10, rtol=0.)
        self.e0, self.h, self.d = _blocks(self.ref, self.b)

    def _field(self, h1ao):
        # Share only the converged reference vector and orbital coefficients.
        r = self.r
        ci = r._space.data.string._half[()]
        return mrpt2_ref.Reference(self.mc.mol, r.mo_coeff, ci,
                                   self.mc.ncore-r.nfrozen, self.mc.ncas, self.mc.nelecas,
                                   nfrozen=r.nfrozen, h1ao=h1ao)

    def _rdm(self, states):
        sp = self.ref.full_space()
        states = states.reshape(-1, sp.na, sp.nb)
        idx = range(self.ref.norb)
        return np.array([[np.einsum('zij,zij->z', states, sp.apply(p, q, states))
                          for q in idx] for p in idx]).transpose(2, 0, 1)

    def densities(self):
        """Full determinants at complex coupling, then Fourier extraction."""
        r, ref, order = self.r, self.ref, self.r.order
        e, x = zip(*[_point(self.h, self.d, z, r.renormalize) for z in self.z])
        energies = _coefficients(e, self.radius, order)
        psi = ref.c0.ravel() + np.array(x) @ self.b
        norm = np.einsum('zi,zi->z', psi, psi)[:, None, None]
        dm = self._rdm(psi)
        if r.renormalize:
            dm /= norm
        else:
            dm -= (norm - 1.)*ref.dm1
        # A one-electron source internal to core, active or virtual
        # enters H_D. All remaining elements enter via z V.
        classes = np.repeat([0, 1, 2], [ref.ncore, ref.ncas, ref.nvir])
        same = classes[:, None] == classes[None, :]
        fixed = ref.dm1 + self.z[:, None, None] * (dm-ref.dm1)
        dyall = np.where(same, dm, fixed)
        result = {}
        for key, samples in [('dyall', dyall), ('fixed', fixed)]:
            result[key] = _coefficients(samples, self.radius, order)
        y = _coefficients(x, self.radius, order//2)[1:].sum(axis=0)
        phi = ref.c0.ravel() + y @ self.b
        result['expectation'] = self._rdm(phi)[0] / (phi @ phi)
        return energies, result

    def finite_field(self, operator, kind, steps=(.002, .001)):
        """Differentiate the coefficients from a direct field-dependent solve.

        A unit field recomputes the complete Hamiltonian and Dyall operator.
        Both are affine in this field with the reference held fixed.
        """
        r = self.r
        e1, h1, d1 = _blocks(self._field(self.mc.get_hcore()+operator), self.b)
        if kind == 'fixed':
            d1 = self.d
        elif kind != 'dyall':
            raise ValueError(kind)

        def energy(field):
            h = self.h + field * (h1-self.h)
            d = self.d + field * (d1-self.d)
            samples = [_point(h, d, z, r.renormalize)[0] for z in self.z]
            increments = _coefficients(samples, self.radius, r.order)
            increments[0] += self.e0 + field * (e1-self.e0)
            return increments

        return np.array([(energy(h)-energy(-h))/(2*h) for h in steps])


def validate(mc, r, *, fields=True, radius=.4):
    ref = Determinants(mc, r, radius=radius)
    p = r.properties()
    energy, dm = ref.densities()
    report = dict(order=r.order, normalized=r.renormalize, configurations=r.dimension,
                  determinants=ref.b.shape[1], radius=radius,
                  energy=float(max(abs(energy-r.energies).max(), abs(ref.e0-r.e_ref))))
    f = r.nfrozen
    for kind, target in dm.items():
        actual = p.make_rdm1(kind=kind, by_order=kind != 'expectation')
        report[kind] = float(abs(actual[..., f:, f:] - target).max())
    if fields:
        rng = np.random.default_rng(726)
        a = rng.standard_normal((mc.mol.nao, mc.mol.nao))
        op = .5 * (a+a.T)
        position = mc.mol.intor('int1e_r', comp=3)
        nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
        for kind in ('dyall', 'fixed'):
            for name, operator in zip(('x', 'y', 'z', 'random'), (*position, op)):
                slopes = ref.finite_field(operator, kind)
                if name == 'random':
                    exact = p.one_body(op, ao_repr=True, kind=kind, by_order=True)
                else:
                    slopes *= -1.
                    slopes[:, 0] += nuclear['xyz'.index(name)]
                    exact = p.dipole(kind=kind, by_order=True)[:, 'xyz'.index(name)]
                slopes = np.vstack((slopes, (4*slopes[1]-slopes[0])/3))
                report[f'{kind}_{name}'] = abs(slopes-exact).max(axis=1).tolist()
    return report


if __name__ == '__main__':
    mc = reference()
    for norm in (False, True):
        r = fic_nevpt(mc, 7, renormalize=norm)
        print(json.dumps(validate(mc, r)), flush=True)
        print(json.dumps(validate(mc, r, fields=False, radius=.3)), flush=True)
