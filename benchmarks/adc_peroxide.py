"""Geometry and transition-moment controls on the peroxide of Scott et al."""
import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from .adc_ops import peroxide

# Half last-place units of the four printed MP2 geometry parameters in III C.
CENTER = np.array([1.452, .967, 99.67, 112.16])
HALF = np.array([.0005, .0005, .005, .005])
BASIS = 'd-aug-cc-pvtz'


def variations():
    yield 'center', CENTER.copy()
    for key, delta in zip(('oo', 'oh', 'bend', 'twist'), np.diag(HALF)):
        yield key+'+', CENTER+delta
        yield key+'-', CENTER-delta


def corners():
    """All vertices of the rounding box. No assumption of a linear response."""
    for mask in product('+-', repeat=4):
        signs = np.array([1. if x == '+' else -1. for x in mask])
        yield 'vertex'+''.join(mask), CENTER+signs*HALF


def molecule(parameters, basis=BASIS, *, cart=False):
    oo, oh, theta, phi = parameters
    theta, phi = np.deg2rad([theta, phi])
    h = oh*np.sin(theta)
    z = oh*np.cos(theta)
    atom = [('O', (0., 0., 0.)), ('O', (0., 0., oo)), ('H', (h, 0., z)),
            ('H', (h*np.cos(phi), h*np.sin(phi), oo-z))]
    return gto.M(atom=atom, basis=basis, cart=cart, verbose=0)


def reference(mol, cache=None):
    if mol.charge or mol.spin or mol.has_ecp():
        raise ValueError('expected neutral all-electron closed-shell molecule')
    mf = scf.RHF(mol)
    mf.max_memory = 14000
    if cache is not None and cache.is_file():
        with np.load(cache) as data:
            # Libcint offsets and PySCF's nuclear energy cache can differ.
            old, new = json.loads(data['molecule'].item()), json.loads(mol.dumps())
            if any(old[k] != new[k] for k in ('_atom', '_basis', 'cart')):
                raise ValueError('mismatched cached molecule')
            mf.mo_coeff, mf.mo_energy, mf.mo_occ = (data[k].copy() for k in ('c', 'e', 'occ'))
            mf.e_tot = float(data['hf'])
        if (mf.mo_coeff.shape != (mol.nao, mol.nao) or mf.mo_energy.shape != (mol.nao,)
                or not np.array_equal(mf.mo_occ, 2*(np.arange(mol.nao) < mol.nelectron//2))
                or not np.isfinite(mf.e_tot) or not np.isfinite(mf.mo_energy).all()
                or not np.isfinite(mf.mo_coeff).all() or np.any(np.diff(mf.mo_energy) < -1.e-10)):
            raise ValueError('invalid cached closed-shell orbitals')
        np.testing.assert_allclose(mf.mo_coeff.T @ mf.get_ovlp() @ mf.mo_coeff,
                                   np.eye(mol.nao), rtol=0., atol=1.e-8)
        mf.converged = True
    else:
        mf.run(conv_tol=1.e-12, conv_tol_grad=3.e-7, max_cycle=100)
        if not mf.converged:
            raise RuntimeError('peroxide RHF did not converge')
        if cache is not None:
            np.savez(cache, c=mf.mo_coeff, e=mf.mo_energy, occ=mf.mo_occ,
                     hf=mf.e_tot, molecule=mol.dumps())
    mf._eri = None
    return mf


def transitions(es, x):
    """Spin-summed particle-row transition densities from hole-row X."""
    return np.sqrt(2.)*es.mo_coeff @ np.asarray(x).transpose(0, 2, 1) @ es.mo_coeff.T


def _norms(mol, dm):
    s = mol.intor_symmetric('int1e_ovlp')
    return np.sqrt(np.einsum('xij,xij->x', dm, s @ dm @ s))


@dataclass
class States:
    mol: object
    dm: np.ndarray

    @classmethod
    def from_solver(cls, es):
        dm = transitions(es, es.X)
        size = _norms(es.mol, dm)
        if not np.isfinite(size).all() or np.any(size < 1.e-10):
            raise ValueError('cannot track a vanishing transition')
        return cls(es.mol, dm/size[:, None, None])

    def match(self, other):
        """Require the maximum transition-density overlap to remain on each diagonal."""
        if len(other.dm) != len(self.dm) or not len(self.dm):
            raise ValueError('compare the same number of states')
        s = gto.intor_cross('int1e_ovlp', self.mol, other.mol)
        overlap = np.abs(np.einsum('xij,yij->xy', s.T @ self.dm @ s, other.dm))
        if (not np.isfinite(overlap).all() or np.min(overlap.diagonal()) < .95
                or not np.array_equal(overlap.argmax(axis=1), np.arange(len(self.dm)))):
            raise RuntimeError(f'unresolved displaced spectrum {overlap}')
        return overlap.diagonal().tolist()

    def parity(self):
        """Check C2 using the electric dipoles. The twofold axis bisects the OH vectors."""
        o1, o2, h1, h2 = self.mol.atom_coords()
        bisector = h1+h2-o1-o2
        axis = bisector/np.linalg.norm(bisector)
        dipoles = np.einsum('xij,nji->nx', self.mol.intor('int1e_r'), self.dm)
        norms = np.linalg.norm(dipoles, axis=1)
        if np.any(norms < 1.e-9):
            raise ValueError('cannot assign C2 from a dark transition')
        u = dipoles/norms[:, None]
        alignment = 2*(u @ axis)**2-1
        if not np.allclose(np.abs(alignment), 1., atol=2.e-5, rtol=0.):
            raise RuntimeError(f'mixed C2 assignment {alignment}')
        return ''.join('A' if x > 0 else 'B' for x in alignment)


def properties(es, x):
    """Contract ordered transition matrices with independent r, grad and L integrals."""
    from pyscf.data.nist import HARTREE2EV
    from electrolites.ecd import AU2CGS_R
    from .adc_ops import direct
    density = transitions(es, x)
    r = direct(es.mol, es.E, density, np.zeros(3))
    return np.column_stack((es.E*HARTREE2EV, r['R_length']*AU2CGS_R,
                            r['R_velocity']*AU2CGS_R, r['f_length']*1000., r['f_velocity']*1000.))


def component_controls(es):
    """Reuse converged right vectors, changing only MP2 singles or doubles in X."""
    from copy import copy
    import cupy as cp
    for name, singles, doubles in [('complete', True, True), ('without_t2', True, False),
                                   ('without_t1', False, True), ('without_both', False, False)]:
        other = copy(es)
        other.U = cp.asarray(es.U).copy()
        other.E = cp.asarray(es.E)
        if not singles:
            other.t1 = (None,)
        if not doubles:
            other.t2 = (es.t2[0], None)
        _, x = other.get_properties(len(es.E))
        if name == 'complete':
            np.testing.assert_allclose(cp.asnumpy(x), es.X, atol=1.e-10)
        yield name, properties(es, cp.asnumpy(x))


def spectrum(mf, nroots, *, frozen=None, components=False, conventional=False):
    from electrolites.adc_gpu import RADC
    adc = RADC(mf, frozen=frozen, compute_properties=True, approx_trans_moments=False)
    eris = None
    if conventional:
        import cupy as cp
        from .adc_ops import conventional_blocks, host_pairs
        eris = conventional_blocks(adc, cp.asarray(host_pairs(mf)), cp)
    else:
        adc.density_fit('aug-cc-pvtz-ri')
    adc.conv_tol, adc.tol_residual = 1.e-11, 3.e-8
    adc.max_cycle, adc.max_space = 140, 110
    adc.kernel(nroots=nroots, eris=eris)
    es = adc._adc_es
    if not all(es.conv):
        raise RuntimeError('unconverged ADC roots')
    values = properties(es, es.X)
    np.testing.assert_allclose(values[:, 3], 1000*es.P, rtol=1.e-9, atol=1.e-9)
    result = dict(nao=mf.mol.nao, hf=mf.e_tot, frozen=frozen, spectrum=values.tolist())
    if components:
        result.update({key: vals.tolist() for key, vals in component_controls(es)})
    return result, States.from_solver(es)


def independent(mf, nroots, guesses, threads, max_subspace=42):
    """Conventional ADC(2) with a separate solver, integrals and property contraction."""
    import adcc
    from pyscf.data.nist import HARTREE2EV
    from electrolites.ecd import AU2CGS_R
    adcc.set_n_threads(threads)
    states = adcc.adc2(mf, n_singlets=nroots, n_guesses=guesses, max_subspace=max_subspace,
                       conv_tol=5.e-8, max_iter=75, output=None)
    if not states.converged:
        raise RuntimeError('unconverged adcc roots')
    values = np.column_stack((states.excitation_energy*HARTREE2EV,
                              states.rotatory_strength_length((0., 0., 0.))*AU2CGS_R,
                              states.rotatory_strength*AU2CGS_R,
                              states.oscillator_strength*1.e3,
                              states.oscillator_strength_velocity*1.e3))
    return dict(nao=mf.mol.nao, hf=mf.e_tot, adcc=adcc.__version__, guesses=guesses, max_subspace=max_subspace,
                spectrum=values.tolist())


DATA = Path(__file__).with_name('data')/'adc_peroxide.json'


def summarize(rows):
    """Check internal identities and report changes in the five spectral columns."""
    ref = np.asarray(rows['ri']['spectrum'])
    original = np.asarray(rows['conventional']['spectrum'])
    box = rows['spherical']
    if {r['case'] for r in box} != set(dict(variations(), **dict(corners()))) or len(box) != 25:
        raise ValueError('incomplete geometry series')
    parameters = dict(variations(), **dict(corners()))
    for r in box:
        np.testing.assert_array_equal(r['parameters'], parameters[r['case']])
        if r['parity'] != rows['ri']['parity'] or r['nao'] != 188:
            raise ValueError('inconsistent spherical state assignment')
    series = np.array([r['spectrum'] for r in box])
    overlap = min(min(r['overlap']) for r in box if r['case'] != 'center')
    cart, = [r for r in rows['cartesian'] if r['case'] == 'cart']
    ext = np.asarray(rows['independent']['spectrum'])
    for label in ('ri', 'conventional', 'frozen'):
        r = rows[label]
        np.testing.assert_allclose(r['complete'], r['spectrum'], atol=1.e-9, rtol=0.)
        for key in ('without_t1', 'without_t2', 'without_both'):
            np.testing.assert_array_equal(np.array(r[key])[:, 0], np.array(r['spectrum'])[:, 0])

    return dict(overlap=overlap, cart_overlap=min(cart['overlap']),
                envelope=np.ptp(series, axis=0).max(axis=0).tolist(),
                minimum=series[:, 0].min(axis=0).tolist(), maximum=series[:, 0].max(axis=0).tolist(),
                geometry=abs(series-ref).max(axis=(0, 1)).tolist(),
                conventional=abs(original-ref).max(axis=0).tolist(),
                adcc=abs(original[:len(ext)]-ext).max(axis=0).tolist(),
                cart_shift=(np.asarray(cart['spectrum'])[0]-ref[0]).tolist(),
                frozen_shift=(np.asarray(rows['frozen']['spectrum'])[0]-ref[0]).tolist(),
                conventional_velocity={label: rows['conventional'][label][0][2] for label in
                                       ('complete', 'without_t1', 'without_t2', 'without_both')})


def main():
    import gc
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys', nargs='*', help='center, oo+, oo-, oh+, oh-, bend+/-, twist+/-, cart')
    parser.add_argument('--nroots', type=int, default=4)
    parser.add_argument('--summary', action='store_true', help='summarize the archived controls')
    parser.add_argument('--corners', action='store_true', help='also visit all 16 vertices')
    parser.add_argument('--conventional', action='store_true', help='use host-packed conventional ERIs')
    parser.add_argument('--adcc', action='store_true', help='conventional adcc controls on the CPU')
    parser.add_argument('--guesses', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-subspace', type=int, default=42)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--components', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.summary:
        print(json.dumps(summarize(json.loads(DATA.read_text())), indent=2))
        return
    if args.adcc and (args.components or args.freeze or args.conventional):
        parser.error('adcc runs only the complete all-electron conventional control')
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    settings = dict(variations(), cart=CENTER)
    settings.update(corners())
    keys = args.keys or list(dict(variations()))
    if args.corners:
        keys.extend(dict(corners()))
    if set(keys)-set(settings):
        parser.error('unknown variation')
    first = None
    for key in keys:
        mol = molecule(settings[key], cart=key == 'cart')
        if key == 'center':
            np.testing.assert_allclose(mol.atom_coords(), peroxide(basis=BASIS).atom_coords())
        cache = args.cache/(key+'.npz') if args.cache else None
        mf = reference(mol, cache)
        if args.adcc:
            result = independent(mf, args.nroots, args.guesses, args.threads, args.max_subspace)
        else:
            import cupy as cp
            result, states = spectrum(mf, args.nroots, frozen=2 if args.freeze else None,
                                      components=args.components, conventional=args.conventional)
            result.update(conventional=args.conventional, parity=states.parity())
            if key == 'center':
                first = states
            elif first is not None:
                result['overlap'] = first.match(states)
        print(json.dumps(dict(case=key, parameters=settings[key].tolist(), **result)), flush=True)
        del mf
        gc.collect()
        if not args.adcc:
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
