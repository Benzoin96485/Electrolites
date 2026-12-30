"""Independent spin blocks and displaced state energies for pressure response.

python -m benchmarks.pressure_td water_rhf_pv --full --fd all --explicit
python -m benchmarks.pressure_td nh2_pbe0 --solvent opt --gpu --fd direction
python -m benchmarks.pressure_td water_negative --basis def2-svp --suppress --fd direction
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import elements, nist
from pyscf.tdscf.uhf import get_ab

from electrolites import pressure, pressure_td
from electrolites._population import host
from .pressure_hessian import CASES
from .triplet_fd import _match
from .triplet_grad import _polish
from .utd_cpcm import _perturb, _plus


def solve(name, *, full=False, triplet=False, surface='ISWIG', solvent=None,
          basis='sto-3g', order=17, level=1, gpu=False, suppress=False, nstates=4,
          delta=None, field=None, dg=0., dv=0., ds=0., do=0., xc=None, prepare=None):
    case = CASES[name]
    mol = gto.M(atom=[(a[0], a[1:]) for a in case['atoms']], basis=basis,
                spin=case['spin'], verbose=0)
    if delta is not None:
        mol.set_geom_(mol.atom_coords()+delta, unit='Bohr')
    if xc is None and 'HF' in case['method']:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc or case['method'].lower())
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    if gpu:
        mf = mf.to_gpu()
    if prepare is not None:
        mf = prepare(mf)
    table = np.zeros(120)
    for symbol, radius in case['radii'].items():
        table[elements.charge(symbol)] = radius/nist.BOHR
    settings = dict(radii_table=table, lebedev_order=order, surface_discretization_method=surface)
    if solvent is None:
        solvent = 'opt' if case['eps'] else 'none'
    if solvent != 'none':
        if surface == 'DROP':
            raise ValueError('DROP does not support LR-C-PCM')
        mf = mf.PCM()
        mf.with_solvent.set(eps=(case['eps'] or 8.)+ds, **settings)
        settings = {}
    elif surface == 'DROP':
        settings.update(scheme='ORCA7')
    if field is not None:
        _perturb(mf, np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r', comp=3)))
    mf = pressure.attach(mf, case['gostshyp']+dg, case['pv']+dv, suppress_negative=suppress, **settings)
    if case['negative']:
        mf.level_shift = .3
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('pressure SCF did not converge')
    _polish(mf, tol=2.e-12)
    if mol.spin and triplet:
        raise ValueError('triplet requires a closed shell')
    return pressure_td.solve(mf, nstates=nstates, tda=not full,
                             singlet=None if mol.spin else not triplet,
                             equilibrium=solvent == 'eq',
                             optical=1.9+do if solvent == 'opt' else None)


def explicit(result, step=5.e-6):
    """CPU spin-orbital PySCF matrices, direct potential differences, signed eig."""
    if result._field.xp is not np:
        raise ValueError('run the independent explicit reference on CPU')
    mf = result._bare._scf
    restricted = result.singlet is not None
    if restricted:
        mf = mf.to_uks() if hasattr(mf, 'xc') else mf.to_uhf()
    a, b = get_ab(mf)
    pairs = []
    for c, occ in zip(mf.mo_coeff, mf.mo_occ):
        o, v = c[:, occ > 0], c[:, occ == 0]
        pairs.append(np.einsum('pi,qa->iapq', o, v).reshape(-1, mf.mol.nao, mf.mol.nao))
    na, nb = map(len, pairs)
    product = pairs[0] if restricted else np.concatenate(pairs)
    factor = (2. if result.singlet else 0.) if restricted else 1.
    extra = 0.
    if factor:
        m = result._field.model
        d = mf.make_rdm1().sum(axis=0)
        # A and B receive the same symmetric correction. Differentiate the
        # actual SCF potential, bypassing both pressure response functions.
        def potentials(h):
            return np.array([m.kernel(d+h*.5*(p+p.T))[1] for p in product])

        value = (potentials(step)-potentials(-step))/(2*step)
        m.kernel(d)
        if result._field.pcm is not None:
            td = result._original
            pcm = td._scf.with_solvent if td.equilibrium_solvation else td.with_solvent
            value += pcm._B_dot_x(product)
        extra = factor*np.einsum('aij,bij->ab', product, value)

    def matrix(blocks):
        aa, ab, bb = blocks
        aa, ab = aa.reshape(na, na), ab.reshape(na, nb)
        if restricted:
            return aa+(ab if result.singlet else -ab)+extra
        return np.block([[aa, ab], [ab.T, bb.reshape(nb, nb)]])+extra

    a, b = matrix(a), matrix(b)
    e = np.linalg.eigvals(a if result.tda else np.block([[a, b], [-b, -a]]))
    if abs(e.imag).max() > 1.e-8:
        raise ValueError('unstable explicit response')
    ref = np.sort(e.real[e.real > 0])
    if len(ref) != len(a):
        raise ValueError('incomplete positive branch')
    return float(np.max(abs(result.e-ref[:len(result.e)])))


def match(result, state, other):
    left, right = result._bare, other._bare
    if result.singlet is not None:
        return _match(left, state, right)
    s = gto.intor_cross('int1e_ovlp', left.mol, right.mol)
    projected = s.T @ _plus(left, state) @ s
    scores = np.array([abs((projected*_plus(right, k+1)).sum()) for k in range(len(right.xy))])
    k = int(scores.argmax())
    if scores[k] < .99 or np.any(np.delete(scores, k) > .5):
        raise RuntimeError(f'unresolved unrestricted root, overlaps {scores}')
    return k, float(scores[k])


def displaced(result, state, target, name, options, fd):
    """Total and excitation energies only, with fresh SCF and TD roots."""
    mol = result.mol
    overlaps = []
    errors = {}
    path = pressure_td.slopes
    eps = target.get('cpcm')

    def values(**changes):
        other = solve(name, **options, **changes)
        k, score = match(result, state, other)
        overlaps.append(score)
        e = float(other._bare.e[k])
        return np.array([other._scf_energy+e, e])

    def compare(key, h, exact, probes):
        rows = []
        for probe in probes:
            def energy(x):
                return values(**probe(x))[..., :exact.shape[-1]]
            if key in ('dg', 'dv') and target['pressure']['gostshyp' if key == 'dg' else 'pv'] == 0.:
                zero = np.array([target['energy'], target['excitation']])
                diffs = [(-3*zero+4*energy(x)-energy(2*x))/(2*x) for x in (h, h/2)]
            else:
                diffs = [(energy(x)-energy(-x))/(2*x) for x in (h, h/2)]
            rows.append([*diffs, (4*diffs[1]-diffs[0])/3.])
        errors[key] = abs(np.array(rows)-exact[:, None, :]).max(axis=0).tolist()

    for key, h, rates in (('dg', .01, dict(pv=0.)), ('dv', .01, dict(gostshyp=0.)),
                          ('ds', .005, dict(gostshyp=0., pv=0., static=1.)),
                          ('do', .001, dict(gostshyp=0., pv=0., optical=1.))):
        if key == 'ds' and not eps or key == 'do' and (not eps or eps['equilibrium']):
            continue
        slopes = path(target, **rates)
        compare(key, h, np.array([[slopes['total'], slopes['excitation']]]), [lambda x: {key: x}])
    axes = np.eye(mol.natm*3).reshape(-1, mol.natm, 3)
    unit = np.eye(3)
    if fd == 'direction':
        axes = axes[[4]]
        unit = unit[[2]]
    compare('geometry', .0002, np.einsum('aij,ij->a', axes, target['gradient'])[:, None],
            [lambda x, u=u: dict(delta=u*x) for u in axes])
    nuclear = mol.atom_charges() @ mol.atom_coords()
    compare('field', .0001, (unit @ (nuclear-target['dipole']))[:, None],
            [lambda x, u=u: dict(field=u*x) for u in unit])
    return dict(minimum_overlap=min(overlaps), count=len(overlaps), errors=errors)


def benchmark(name, *, state=1, fd='none', check=False, **options):
    start = perf_counter()
    result = solve(name, **options)
    d = pressure_td.analyze(result, state)
    entry = dict(case=name, options=options, state=state, seconds=perf_counter()-start,
                 roots=host(result.e).tolist(), f=result.oscillator_strength().tolist())
    for key in ('energy', 'excitation', 'separation', 'root_residual', 'orbital_residual',
                'fock_residual', 'workspace_mb'):
        entry[key] = d[key]
    for key in ('gradient', 'dipole', 'density'):
        entry[key] = host(d[key]).tolist()
    entry['translation'] = float(abs(d['gradient'].sum(axis=0)).max())
    for key in ('pressure', 'cpcm'):
        if key in d:
            entry[key] = {k: v for k, v in d[key].items() if np.isscalar(v)}
    if check:
        entry['explicit_error'] = explicit(result)
    if fd != 'none':
        entry.update(displaced(result, state, d, name, options, fd))
    return entry


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=CASES)
    for option in ('gpu', 'triplet', 'full', 'suppress'):
        p.add_argument('--'+option, action='store_true')
    p.add_argument('--explicit', dest='check', action='store_true')
    p.add_argument('--basis', default='sto-3g')
    p.add_argument('--xc')
    p.add_argument('--state', type=int, default=1)
    p.add_argument('--level', type=int, default=1)
    p.add_argument('--order', type=int, default=17)
    p.add_argument('--solvent', choices=['eq', 'opt', 'none'])
    p.add_argument('--surface', choices=['ISWIG', 'SWIG', 'DROP'], default='ISWIG')
    p.add_argument('--fd', choices=['none', 'direction', 'all'], default='none')
    print(json.dumps(benchmark(**vars(p.parse_args()))))
