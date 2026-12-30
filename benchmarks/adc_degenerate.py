"""Independent checks of ADC(2) derivative matrices and directional slopes.

    python -m benchmarks.adc_degenerate --cpu-only
    python -m benchmarks.adc_degenerate
"""
import argparse
from dataclasses import dataclass
import json

import numpy as np
from pyscf import gto
from pyscf.adc import radc, radc_amplitudes, radc_ip, radc_ea, radc_ee
from pyscf.adc import uadc, uadc_amplitudes, uadc_ip, uadc_ea, uadc_ee
from scipy.linalg import block_diag, polar

from electrolites import adc_degenerate
from . import radc_grad, uadc_grad
from .adc_df import ao_fit, fitted_reference, independent as spin_adc
from .radc_charged import determinants as doublets
from .radc_cvs import independent as singlets
from .radc_grad import ORIGIN


def molecule(name, basis='sto-3g'):
    if name == 'CH4':
        xyz = .63*np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    else:
        radius, z = {'NH3': (.94, -.38), 'CH3': (1.08, 0.)}[name]
        phi = np.arange(3)*2*np.pi/3
        xyz = [(radius*np.cos(t), radius*np.sin(t), z) for t in phi]
    return gto.M(atom=[(name[0], (0., 0., 0.)), *(('H', r) for r in xyz)],
                 basis=basis, spin=int(name == 'CH3'), verbose=0)


def probe(mol):
    rng = np.random.default_rng(704)
    d = rng.normal(size=(mol.natm, 3))
    field = np.array([.24, -.51, .16])
    shape = ((2,) if mol.spin else ())+(mol.nao, mol.nao)
    x = rng.normal(size=shape)
    return d/np.linalg.norm(d), field, .015*(x+x.swapaxes(-1, -2))


def _refine(mf):
    """Tighten the displaced SCF by independently solving F_vo = 0 numerically."""
    from scipy.linalg import expm
    from scipy.optimize import root

    c = np.asarray(mf.mo_coeff)
    uhf = c.ndim == 3
    occ = mf.nelec if uhf else mf.mol.nelec[:1]
    c = c.reshape(len(occ), mf.mol.nao, mf.mol.nao)
    h = mf.get_hcore()
    n = mf.mol.nao

    def residual(x, save=False):
        orbitals, k = [], 0
        for m, old in zip(occ, c):
            p = m*(n-m)
            u = np.zeros((n, n))
            u[m:, :m] = x[k:k+p].reshape(n-m, m)
            orbitals.append(old @ expm(u-u.T))
            k += p
        dm = mf.make_rdm1(np.array(orbitals) if uhf else orbitals[0], mf.mo_occ)
        v = mf.get_veff(dm=dm)
        f = [a.T @ b @ a for a, b in zip(orbitals, (h+v).reshape(c.shape))]
        if save:
            eps, coef = [], []
            for m, a, b in zip(occ, orbitals, f):
                i, r = np.linalg.eigh(b[:m, :m])
                j, t = np.linalg.eigh(b[m:, m:])
                eps.append(np.r_[i, j])
                coef.append(a @ block_diag(r, t))
            mf.mo_coeff = np.array(coef) if uhf else coef[0]
            mf.mo_energy = np.array(eps) if uhf else eps[0]
            mf.e_tot = mf.energy_tot(dm=dm, h1e=h, vhf=v)
        return np.concatenate([a[m:, :m].ravel() for a, m in zip(f, occ)])

    x = np.zeros(sum(m*(n-m) for m in occ))
    solution = root(residual, x, method='hybr', options={'eps': 1.e-12})
    if (not np.linalg.norm(solution.x) < 1.e-6
            or not np.linalg.norm(residual(solution.x, save=True)) < 1.e-12):
        raise RuntimeError('SCF orbital refinement failed')
    return mf


def _rotate(kind, frames):
    """Represent the MO polar factors on the independent ADC coordinates."""
    kron = np.kron
    if len(frames) == 1:
        o, v = frames[0]
        if kind == 'ee':
            return block_diag(kron(o, v), kron(kron(o, o), kron(v, v)))
        p, q = (o, v) if kind == 'ip' else (v, o)
        return block_diag(p, kron(q, kron(p, p)))

    def wedge(c):
        i, j = np.tril_indices(len(c), -1)
        k, m = i[:, None], j[:, None]
        return c[k, i]*c[m, j]-c[k, j]*c[m, i]

    (i, a), (j, b) = frames
    if kind == 'ee':
        return block_diag(kron(i, a), kron(j, b), kron(wedge(i), wedge(a)),
                          kron(kron(i, j), kron(a, b)), kron(wedge(j), wedge(b)))
    if kind == 'ip':
        return block_diag(i, j, kron(a, wedge(i)), kron(b, kron(j, i)),
                          kron(a, kron(i, j)), kron(b, wedge(j)))
    return block_diag(a, b, kron(i, wedge(a)), kron(j, kron(a, b)),
                      kron(i, kron(b, a)), kron(j, wedge(b)))


def _transport(old, new, kind, core, frozen):
    """Separate polar alignments of each active core, valence and virtual frame."""
    s = gto.intor_cross('int1e_ovlp', new.mol, old.mol)
    old_c, new_c = (np.asarray(x.mo_coeff).reshape(-1, x.mol.nao, x.mol.nao) for x in (old, new))
    frames = []
    for n, c, d in zip(old.mol.nelec, old_c, new_c):
        cross = d.T @ s @ c

        def block(indices):
            p = [j for j in indices if j not in frozen]
            return polar(cross[np.ix_(p, p)])[0]

        # All benchmark CVS cases select the 1s orbital.
        occ = block_diag(block([0]), block(range(1, n))) if core else block(range(n))
        frames.append((occ, block(range(n, old.mol.nao))))
    return _rotate(kind, frames)


@dataclass(frozen=True)
class Model:
    name: str
    sector: str
    fit: bool = False
    frozen: tuple = ()

    @property
    def uhf(self):
        return self.name == 'CH3'

    @property
    def kind(self):
        return self.sector.split('-')[-1]

    @property
    def cvs(self):
        return self.sector.startswith('cvs-')

    @property
    def core(self):
        if self.uhf:
            return ((0,), (0,)) if self.cvs else None
        return (0,) if self.cvs else ()

    @property
    def excluded(self):
        return self.sector == 'cvs-ee'

    @property
    def active_options(self):
        frozen = (self.frozen,)*2 if self.uhf else self.frozen
        return dict(core=self.core, frozen=frozen, correlate_core=not self.excluded,
                    include_double_core=not self.excluded)

    def reference(self, mol, **kwargs):
        module = uadc_grad if self.uhf else radc_grad
        mf, shift = module.reference(mol, **kwargs)
        return _refine(mf), shift

    def solve(self, mf, gpu=False, nroots=8):
        module = uadc_grad if self.uhf else radc_grad
        return module.solver(mf, self.kind, **self.active_options, fit=self.fit,
                             gpu=gpu, nroots=nroots)

    def independent(self, mf, eri=None, nroots=8):
        """Ground and root energies via determinant or spin-orbital matrices."""
        opt = self.active_options
        if self.uhf:
            data = spin_adc(mf, eri, self.kind, nroots=nroots, approximate=True, **opt)
        elif self.kind == 'ee':
            if not self.cvs:
                opt['core'] = tuple(np.flatnonzero(mf.mo_occ))
            data = singlets(mf, 'ee', eri=eri, nroots=nroots, **opt)
        else:
            data = doublets(mf, self.kind, eri=eri, nroots=nroots, **opt)
        return mf.e_tot+data.mp2, data.energy

    def transported(self, mf, eri, transform, result):
        """PySCF M at a displaced point between transported, fixed bra/ket vectors."""
        base = fitted_reference(mf, eri) if eri is not None else mf
        if self.uhf:
            parent, amp = uadc.UADC, uadc_amplitudes
            cls = dict(ip=uadc_ip.UADCIP, ea=uadc_ea.UADCEA, ee=uadc_ee.UADCEE)
        else:
            parent, amp = radc.RADC, radc_amplitudes
            cls = dict(ip=radc_ip.RADCIP, ea=radc_ea.RADCEA, ee=radc_ee.RADCEE)
        a = parent(base, frozen=self.active_options['frozen'] if self.frozen else None)
        a.method_type, a.compute_properties, a.approx_trans_moments = self.kind, False, True
        eris = a.transform_integrals()
        a.e_corr, a.t1, a.t2 = amp.compute_amplitudes_energy(a, eris)
        if self.excluded:
            # CVS-EE omits selected MP2 pairs but keeps the unmasked interaction.
            for t in a.t2[0] if self.uhf else [a.t2[0]]:
                t[0] = 0.
                t[:, 0] = 0.
            args = (a.t1, a.t2) if self.uhf else (a.t2,)
            a.e_corr = amp.compute_energy(a, *args, eris)
        es = cls[self.kind](a)
        apply = es.matvec(es.get_imds(eris), eris)
        right, left = transform @ result.right.T, transform @ result.left.T
        matrix = left.T @ np.column_stack([apply(x.copy()) for x in right.T])
        np.testing.assert_allclose(matrix.T, matrix, atol=1.e-10, rtol=0.)
        return mf.e_tot+a.e_corr, matrix

    def derivative(self, mf, result, motion=None, field=None, potential=None, *,
                   step=5.e-4, spectrum=True):
        """Two independent fourth-order stencils. Reverse energy order at negative h."""
        ids = list(result.indices)
        identity = np.eye(len(ids))

        def point(h, only_energies):
            mol = mf.mol
            if motion is not None:
                mol = mol.set_geom_(mol.atom_coords()+h*motion, unit='Bohr', inplace=False)
            new, shift = self.reference(mol, field=None if field is None else h*field,
                                        potential=None if potential is None else h*potential)
            eri = ao_fit(mol) if self.fit else None
            out = []
            if not only_energies:
                transform = _transport(mf, new, self.kind, self.cvs, self.frozen)
                ref, matrix = self.transported(new, eri, transform, result)
                out = [matrix+(ref+shift)*identity, matrix]
            if spectrum:
                energy, roots = self.independent(new, eri, nroots=ids[-1]+1)
                if not only_energies:
                    np.testing.assert_allclose(ref, energy, atol=1.e-10, rtol=0.)
                w = roots[ids if h > 0 else ids[::-1]]
                out.extend([np.diag(energy+shift+w), np.diag(w)])
            return np.stack(out)

        def difference(h, only_energies=False):
            return (point(h, only_energies)-point(-h, only_energies))/(2*h)

        a, b = difference(step), difference(2*step)
        out = (4*a-b)/3
        if spectrum:
            # Tied first-order slopes can split at second order. Reversing
            # their internal order then leaves O(h) in a two-sided quotient.
            # Extrapolate all powers through h^3 using four positive radii.
            out[2:] = (4*difference(.5*step, True)-6*a[2:]
                       + 4*difference(1.5*step, True)-b[2:])
        return out


def first_group(energies):
    gaps = np.diff(energies)
    if not np.isfinite(gaps).all() or np.any(gaps < -1.e-7):
        raise ValueError('expected a sorted finite spectrum')
    for group in np.split(np.arange(len(energies)), np.flatnonzero(gaps > 1.e-7)+1):
        if len(group) > 1 and group[-1] < len(energies)-1:
            return tuple(map(int, group))
    raise ValueError('no complete degenerate cluster with a higher buffer root')


def check(model, gpu, cartesian=False):
    mol = molecule(model.name)
    mf, _ = model.reference(mol)
    ref, roots = model.independent(mf, ao_fit(mol) if model.fit else None)
    indices = first_group(roots)
    a = model.solve(mf, gpu)
    result = adc_degenerate.kernel(a, indices, origin=ORIGIN)
    np.testing.assert_allclose(result.omega, roots[list(indices)], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(result.centroid.reference_energy, ref, atol=1.e-9, rtol=0.)
    motion, field, potential = probe(mol)
    tests = [(motion, None, None), (None, field, None), (None, None, potential)]
    if cartesian:
        tests.extend((d, None, None) for d in np.eye(motion.size).reshape(-1, mol.natm, 3))
        tests.extend((None, f, None) for f in np.eye(3))
    errors = dict(matrix=0., slopes=0.)
    for i, (d, f, v) in enumerate(tests):
        target = model.derivative(mf, result, d, f, v, spectrum=i < 3)
        for j in (0, 1):
            opts = dict(field=f, potential=v, relative=bool(j))
            value = result.directional_matrix(d, **opts)
            errors['matrix'] = max(errors['matrix'], abs(value-target[j]).max())
            if i < 3:
                err = abs(result.slopes(d, **opts)-target[j+2].diagonal()).max()
                errors['slopes'] = max(errors['slopes'], err)
    print(json.dumps(dict(name=model.name, sector=model.sector, fit=model.fit,
                          frozen=model.frozen, gpu=gpu, indices=result.indices, spread=result.spread,
                          omega=result.omega, gap=result.gap, residual=result.centroid.root_residual,
                          values=result.slopes(motion).tolist(), cartesian=cartesian,
                          **errors)), flush=True)
    if max(errors.values()) > 2.e-6:
        raise AssertionError('analytical and numerical ADC derivatives disagree')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--name', choices=('NH3', 'CH3', 'CH4'))
    parser.add_argument('--sector', choices=('ip', 'ea', 'ee', 'cvs-ip', 'cvs-ee'))
    args = parser.parse_args()
    for name in (args.name,) if args.name else ('NH3', 'CH3', 'CH4'):
        sectors = ('ip',) if name == 'CH4' else ('ip', 'ea', 'ee', 'cvs-ip', 'cvs-ee')
        for sector in (args.sector,) if args.sector else sectors:
            if args.cpu_only and sector == 'cvs-ee':
                continue
            frozen = () if args.full or name == 'CH4' else ((1,) if sector.startswith('cvs')
                                                             else (0, 1))
            check(Model(name, sector, args.fit, frozen), not args.cpu_only, args.cartesian)
