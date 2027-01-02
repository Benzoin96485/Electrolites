"""Independent one-electron and spin fields for open-shell LR-C-PCM roots."""
from functools import partial

import numpy as np
from pyscf import dft, gto, scf
from pyscf.tdscf.uhf import get_ab

from electrolites import excited_population, soc_td
from electrolites._population import array_module, host
from .td_cpcm import PARTITIONS, operators
from .triplet_grad import _polish

MOLECULES = {
    'nh2': ('N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529', 1),
    'ch2': ('C 0 .02 .01; H .01 .98 .43; H 0 -.95 .47', 2),
    'water': ('O 0 0 0; H .1 .75 .52; H 0 -.78 .6', 0),
}
XC = {'vwn': 'lda,vwn', 'cam': 'cam-b3lyp'}


def molecule(system='nh2', basis='sto-3g'):
    atom, spin = MOLECULES[system]
    return gto.M(atom=atom, spin=spin, basis=basis, verbose=0)


def _explicit(td, masks):
    """PySCF spin A/B plus the native solvent response on each AO product."""
    mf = td._scf
    a, b = get_ab(mf.undo_solvent(), frozen=td.frozen)
    ov = []
    for c, occ, mask in zip(mf.mo_coeff, mf.mo_occ, masks):
        bra, ket = c[:, (occ > 0) & mask], c[:, (occ == 0) & mask]
        ov.append(np.einsum('pi,qa->iapq', bra, ket).reshape(-1, len(c), len(c)))
    na, nb = map(len, ov)
    product = np.concatenate(ov)
    pcm = mf.with_solvent if td.equilibrium_solvation else td.with_solvent
    surface = np.einsum('aij,bij->ab', product, pcm._B_dot_x(product))

    def matrix(blocks):
        aa, ab, bb = blocks
        ab = ab.reshape(na, nb)
        return np.block([[aa.reshape(na, na), ab], [ab.T, bb.reshape(nb, nb)]])+surface

    return matrix(a), matrix(b)


def _dense(td, tda, action):
    mf = td._scf
    xp = array_module(mf.mo_coeff)
    masks = host(td.get_frozen_mask()) if td.frozen is not None else np.ones(mf.mo_occ.shape, bool)
    shapes = [(int(((occ > 0) & keep).sum()), int(((occ == 0) & keep).sum()))
              for occ, keep in zip(host(mf.mo_occ), masks)]
    na, nb = map(np.prod, shapes)
    if action:
        a, b = soc_td._action_ab(td.gen_vind()[0], na+nb, tda, xp)
    else:
        a, b = _explicit(td, masks)
    nroots = min(td.nstates, na+nb)
    td.e, x, y = soc_td._diagonalize(a, b, tda, nroots, xp, 1.e-9)

    def split(v):
        return v[:na].reshape(shapes[0]), v[na:].reshape(shapes[1])

    td.converged = np.ones(nroots, dtype=bool)
    td.xy = [(split(x[:, k]), (0, 0) if tda else split(y[:, k])) for k in range(nroots)]
    return td


def _perturb(mf, probe):
    xp = array_module(mf.mo_coeff) if mf.mo_coeff is not None else array_module(mf.get_hcore())
    h = xp.asarray(mf.get_hcore()) + xp.asarray(probe)
    mf.get_hcore = lambda *args: h
    if h.ndim == 3 and hasattr(mf, 'xc'):
        # UKS assumes a spin-independent core when forming its energy. Use
        # separate alpha/beta traces and retain the SCF solvent energy once.
        def energy_elec(dm=None, h1e=None, vhf=None):
            if dm is None:
                dm = mf.make_rdm1()
            if vhf is None:
                vhf = mf.get_veff(mf.mol, dm)
            e2 = vhf.ecoul+vhf.exc
            solvent = getattr(vhf, 'e_solvent', 0.)
            if hasattr(vhf, 'e_solvent'):
                mf.scf_summary['e_solvent'] = float(solvent)
            return float((h*dm).sum()+e2+solvent), float(e2)
        mf.energy_elec = energy_elec


def solve(mol, method='uhf', *, tda=False, equilibrium=False, eps=80.151, optical=1.3328**2,
          order=11, surface='ISWIG', frozen=None, level=0, roots=4, gpu=False, action=False,
          iterative=False, probe=None, point=False, width_table='jcp2005',
          switch_cutoff=None, prepare=None, window=None):
    """Build a fresh solvent, SCF reference and spin-conserving TD problem."""
    hf = method in ('uhf', 'fc')
    if method == 'fc':
        frozen = 1
    mf = scf.UHF(mol) if hf else dft.UKS(mol, xc=XC.get(method, method))
    if gpu:
        from gpu4pyscf import solvent, tdscf  # noqa: F401
        if frozen is not None:
            raise NotImplementedError('no native GPU frozen TD solver')
        mf = mf.to_gpu()
    if prepare is not None:
        mf = prepare(mf)
    if not hf:
        mf.grids.level = level
        mf.small_rho_cutoff = 0
    if not point and (width_table != 'jcp2005' or switch_cutoff is not None):
        raise ValueError('custom width or cutoff requires the point solute model')
    if eps is None:
        if point or equilibrium:
            raise ValueError('point and equilibrium fields require a dielectric')
    elif point:
        from electrolites import td_point_potential
        mf = td_point_potential.attach(mf, eps=eps, lebedev_order=order,
                                       surface_discretization_method=surface,
                                       width_table=width_table, switch_cutoff=switch_cutoff)
    else:
        mf = mf.PCM()
        mf.with_solvent.set(eps=eps, lebedev_order=order, surface_discretization_method=surface)
    if probe is not None:
        _perturb(mf, probe)
    # A nearly dependent DIIS history can fail LAPACK's small symmetric
    # eigenproblem on a displaced geometry. Restart with a shorter
    # history and retain all SCF and polishing thresholds.
    for size in (8, 6, 5):
        mf.diis_space = size
        try:
            mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=180)
        except np.linalg.LinAlgError:
            if size == 5:
                raise
            continue
        if mf.converged:
            break
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    _polish(mf, tol=2.e-12)
    if eps is None:
        if not (tda or hf or iterative):
            if gpu:
                from gpu4pyscf.tdscf.uks import TDDFT
            else:
                from pyscf.tdscf.uks import TDDFT
            td = TDDFT(mf)
        else:
            td = (mf.TDA if tda else mf.TDHF if hf else mf.TDDFT)()
    elif (gpu or action or window is not None) and not (tda or hf or iterative):
        # Keep the full action on pure KS instead of the squared Casida action.
        if gpu:
            from gpu4pyscf.solvent.tdscf.pcm import make_tdscf_object as wrap
            from gpu4pyscf.tdscf.uks import TDDFT
        else:
            from pyscf.solvent._attach_solvent import _for_tdscf as wrap
            from pyscf.tdscf.uks import TDDFT
        td = wrap(TDDFT(mf), equilibrium_solvation=equilibrium)
        if point:
            td = td_point_potential._protect_td(td)
    else:
        driver = mf.TDA if tda else mf.TDHF if hf else mf.TDDFT
        td = driver(equilibrium_solvation=equilibrium)
    td.frozen = frozen
    td.nstates = roots
    if eps is not None and not equilibrium:
        td.with_solvent.eps = optical
        td.with_solvent.build()
    if window is not None:
        if iterative or frozen is not None:
            raise ValueError('select the projected solver in the window options')
        td.set(conv_tol=1.e-10, lindep=1.e-18, max_cycle=150)
        return excited_population.solve_window(td, **window)
    if iterative:
        td.run(conv_tol=1.e-8, lindep=1.e-20 if gpu else 1.e-16, max_cycle=180)
        if len(td.e) != roots or not host(td.converged).all():
            raise RuntimeError('TD roots not converged')
        return td
    return _dense(td, tda, eps is None or gpu or action)


def _plus(td, state):
    x, y = td.xy[state-1]
    mf = td._scf
    masks = host(td.get_frozen_mask()) if td.frozen is not None else np.ones(mf.mo_occ.shape, bool)
    a = []
    norm = 0.
    for c, occ, use, xs, ys in zip(host(mf.mo_coeff), host(mf.mo_occ), masks, x, y):
        p = host(xs)+host(ys)
        norm += np.sum(p*p)
        a.append(c[:, (occ > 0) & use] @ p @ c[:, (occ == 0) & use].T)
    return np.asarray(a)/np.sqrt(norm)


def match(td, state, other):
    """Compare both spin transitions in the cross-geometry AO metric."""
    if not np.array_equal(td.with_solvent.surface['gslice_by_atom'],
                          other.with_solvent.surface['gslice_by_atom']):
        raise RuntimeError('surface size changed')
    s = gto.intor_cross('int1e_ovlp', td.mol, other.mol)
    projected = s.T @ _plus(td, state) @ s
    scores = np.array([abs((projected*_plus(other, k+1)).sum()) for k in range(len(other.xy))])
    k = int(scores.argmax())
    if scores[k] < .99 or np.any(np.delete(scores, k) > .5) or not host(other.converged)[k]:
        raise RuntimeError(f'unresolved unrestricted state, overlaps {scores}')
    return k+1, float(scores[k])


def _probes(td, populations, dm, atom, fields, gradient, fd, step):
    mol = td.mol
    if gradient is not None:
        if fd == 'direction':
            axis = np.random.default_rng(1143).normal(size=gradient.shape)
            axis /= np.linalg.norm(axis)
            yield 'direction', float((gradient*axis).sum()), axis, step
        elif fd in ('axis', 'all'):
            for i in ([2] if fd == 'axis' else range(gradient.size)):
                axis = np.zeros_like(gradient)
                axis.flat[i] = 1.
                yield f'{i//3}{"xyz"[i%3]}', float(gradient.flat[i]), axis, step
    if fields == 'none':
        return
    h = step/5
    if fields in ('basic', 'all'):
        sign = np.array([1., -1.])[:, None, None]
        for key, op in operators(mol, atom, 2):
            if key == 'hirshfeld' and fields != 'all':
                break
            if key == 'mulliken' or fields == 'all':
                target = mol.atom_charge(atom)-populations[key]['charges'][atom]
                yield key+'_charge', float(target), op, h
            if key == 'lowdin' or fields == 'all':
                yield key+'_spin', float(populations[key]['spin'][atom]), sign*op, h
        if fields == 'all':
            z = mol.intor('int1e_r')[2]
            yield 'z_charge', float((dm*z).sum()), z, h
            yield 'z_spin', float((dm*sign*z).sum()), sign*z, h
    if fields in ('all', 'optical'):
        solvent = populations['cpcm']
        if not solvent['equilibrium']:
            f = 1.-1./solvent['transition_eps']
            if not h < f < 1.-h:
                raise ValueError('choose 0 < f +/- step/5 < 1')
            yield 'optical', solvent['coupling']/f, None, h
        elif fields == 'optical':
            raise ValueError('optical probes require a non-equilibrium response')


def differences(td, state, solver, pop, density, *, atom=0, fields='basic', gradient=None,
                fd='none', step=.001):
    rows = []
    ground = None
    if fd != 'none' and pop['cpcm'].get('solute_potential') == 'point':
        from electrolites.td_point_potential import scf_gradient
        from .triplet_cpcm import ground_check
        ground = scf_gradient(td._scf)
    for key, target, op, h in _probes(td, pop, density, atom, fields, gradient, fd, step):
        energies, roots, overlaps, slopes = [], [], [], []
        scf_energies = []
        for delta in (h, h/2):
            for dx in (delta, -delta):
                if key == 'optical':
                    other = solver(td.mol, optical=1./(1./td.with_solvent.eps-dx))
                elif key.endswith(('_charge', '_spin')):
                    other = solver(td.mol, probe=dx*op)
                else:
                    xyz = td.mol.atom_coords()+dx*op
                    other = solver(td.mol.set_geom_(xyz, unit='Bohr', inplace=False))
                k, score = match(td, state, other)
                energies.append(float(other._scf.e_tot)+float(other.e[k-1]))
                scf_energies.append(float(other._scf.e_tot))
                roots.append(k)
                overlaps.append(score)
            slopes.append((energies[-2]-energies[-1])/(2*delta))
        value = (4*slopes[1]-slopes[0])/3
        rows.append(dict(observable=key, target=target, step=h, slopes=slopes, estimate=value,
                         energies=energies, roots=roots, min_overlap=min(overlaps), error=target-value))
        if ground is not None and key != 'optical' and not key.endswith(('_charge', '_spin')):
            rows[-1]['ground'] = ground_check(ground, op, h, scf_energies)
    return rows


def same_vectors(cpu, gpu):
    import cupy as cp
    copy = gpu.copy()
    copy._scf = gpu._scf.copy()
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(copy._scf, key, cp.asarray(getattr(cpu._scf, key)))
    copy._scf.e_tot = cpu._scf.e_tot
    copy.xy = [(tuple(map(cp.asarray, x)), tuple(q if np.isscalar(q) else cp.asarray(q) for q in y))
               for x, y in cpu.xy]
    copy.e, copy.converged = cp.asarray(cpu.e), cpu.converged.copy()
    return copy


def benchmark(case, *, basis='sto-3g', gpu=False, fields='basic', atom=0, fd='none', step=.001,
              **options):
    system, method, mode, regime, root = case.split('-')
    state = int(root)
    if (mode not in ('rpa', 'tda') or regime not in ('eq', 'opt')
            or not 1 <= state <= options.get('roots', 4) or not np.isfinite(step) or step <= 0.):
        raise ValueError('choose e.g. nh2-uhf-rpa-opt-1 and a positive step')
    mol = molecule(system, basis)
    if (fields not in ('all', 'basic', 'none', 'optical') or fd not in ('none', 'direction', 'axis', 'all')
            or not 0 <= atom < mol.natm):
        raise ValueError('invalid observable or atom')
    solver = partial(solve, method=method, gpu=gpu, tda=mode == 'tda',
                     equilibrium=regime == 'eq', **options)
    td = solver(mol)
    d = excited_population.densities(td, state, relaxed=True)
    dm = host(d['relaxed'])
    pop = excited_population.analyze(td, state, relaxed=True, methods=PARTITIONS, level=2)
    grad = None
    results = dict(case=case, basis=basis, atom=atom, roots_e=host(td.e).tolist(),
                   energy=float(td._scf.e_tot)+float(td.e[state-1]), **options)
    for key in ('backend', 'state', 'weight', 'root_residual', 'orbital_residual', 'cpcm'):
        results[key] = d[key]
    results['traces'] = np.einsum('sij,ij->s', dm, host(td._scf.get_ovlp())).tolist()
    for key in PARTITIONS:
        results[key] = {k: pop[key][k].tolist() for k in ('charges', 'spin')}
    if fd != 'none':
        from electrolites import utd_cpcm
        r = utd_cpcm.analyze(td, state)
        grad = r['gradient']
        results.update(gradient=grad.tolist(), translation=float(abs(grad.sum(axis=0)).max()))
    results['checks'] = differences(td, state, solver, pop, dm, atom=atom, fields=fields,
                                    gradient=grad, fd=fd, step=step)
    if gpu:
        cpu = solver(mol, gpu=False, iterative=False, action=False)
        ref = excited_population.densities(cpu, state, relaxed=True)
        cp = excited_population.analyze(cpu, state, relaxed=True, methods=PARTITIONS, level=2)
        results['cpu_delta'] = dict(density=float(abs(dm-ref['relaxed']).max()),
                                    excitation=abs(float(td.e[state-1])-float(cpu.e[state-1])))
        for item in ('charges', 'spin'):
            results['cpu_delta'][item] = max(float(abs(pop[k][item]-cp[k][item]).max())
                                             for k in PARTITIONS)
        same = same_vectors(cpu, td)
        fixed = excited_population.densities(same, state, relaxed=True)
        results['cpu_delta']['fixed_density'] = float(abs(host(fixed['relaxed'])-ref['relaxed']).max())
        if grad is not None:
            control = utd_cpcm.kernel(cpu, state)
            results['cpu_delta']['gradient'] = float(abs(grad-control).max())
            results['cpu_delta']['fixed_gradient'] = float(abs(utd_cpcm.kernel(same, state)-control).max())
    return results


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='+')
    for name in ('gpu', 'action', 'fast', 'iterative', 'point'):
        parser.add_argument('--'+name, action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--roots', type=int, default=4)
    parser.add_argument('--atom', type=int, default=0)
    parser.add_argument('--level', type=int, default=0)
    parser.add_argument('--step', type=float, default=.001)
    parser.add_argument('--order', type=int, default=11)
    parser.add_argument('--surface', choices=('ISWIG', 'SWIG'), default='ISWIG')
    parser.add_argument('--fields', choices=('none', 'basic', 'optical', 'all'), default='basic')
    parser.add_argument('--fd', choices=('none', 'axis', 'direction', 'all'), default='none')
    args = vars(parser.parse_args())
    patches = ()
    if args.pop('fast'):
        if not args['gpu']:
            parser.error('--fast requires --gpu')
        import electrolites
        extras = ('fastpcmbatch',) if args.get('point') else ()
        patches = electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk', *extras)
    for case in args.pop('cases'):
        row = benchmark(case, **args)
        print(json.dumps(dict(row, patches=patches), allow_nan=False), flush=True)
