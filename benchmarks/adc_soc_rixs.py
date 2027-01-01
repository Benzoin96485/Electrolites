"""Spin-orbit RIXS verification and unshifted sulfur 2p window study.

python -m benchmarks.adc_soc_rixs [--gpu] [--argon | --molecule | --adcc]
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf.data.nist import ALPHA, HARTREE2EV

from electrolites import adc_ee, adc_rixs, adc_soc_rixs
from .adc_cvs_soc import P_SHELL, reference, shell
from .adc_soc import _align, _error, _fit, _interaction_matrices, determinants


def roots(mf, frozen, core, nv, nc, *, gpu=False, fit=False, both=False):
    """Four independently counted windows, including complete degenerate groups."""
    return tuple(adc_ee.solve(mf, nc if cvs else nv, triplet=t, gpu=gpu,
                              auxbasis='cc-pvdz-ri' if fit else None,
                              frozen=frozen if cvs else tuple(sorted(frozen+core)),
                              core_orbitals=core if cvs else None, include_double_core=cvs and both)
                 for cvs in (False, True) for t in (False, True))


def _ordered(mf, data, frozen, fit):
    """Fix spatial phases/rotations by ground transition densities alone."""
    v, c = data.valence, data.core
    (vs, vt), (cs, ct) = [(p.metadata['nsinglets'], p.metadata['ntriplets']) for p in (v, c)]
    e, d = determinants(mf, frozen, cs, ct, _fit(mf.mol, fit), valence_roots=(vs, vt),
                        core_orbitals=c.metadata['core_orbitals'],
                        include_double_core=c.metadata['include_double_core'])
    # Determinant order is ground, valence S, CVS S, valence T, CVS T.
    ids = np.arange(len(d))
    iv = np.r_[ids[:1+vs], ids[1+vs+cs:1+vs+cs+3*vt]]
    ic = np.r_[ids[1+vs:1+vs+cs], ids[1+vs+cs+3*vt:]]
    labels = [None]*len(d)
    active = [i for i in range(len(mf.mo_occ)) if i not in frozen]
    left = mf.mo_coeff[:, active].T @ mf.get_ovlp()
    measured = np.zeros_like(d[:1])
    for block, indices in ((v, iv), (c, np.r_[0, ic])):
        for i, j in enumerate(indices):
            labels[j] = block.labels[i]
            measured[0, j] = left @ block.density(0, i) @ left.T
    d = _align(d, measured, labels, e)
    _error(d[:1], measured, 2.e-8)
    return e, d, iv, ic, vs+cs


def _resolvent(hv, hc, dipole, result, incident, width):
    """Direct complex linear solve in the intermediate determinant eigenbasis.

    Back-transform the entire implementation tensor to the valence
    parent basis. Only one overall initial-state phase can then differ.
    """
    ev, u = np.linalg.eigh(hv)
    uv = result['valence_vectors']
    phase = np.vdot(u[:, 0], uv[:, 0])
    ground = u[:, 0]*(phase/abs(phase))
    incoming = np.einsum('xvc,v->cx', dipole.conj(), ground)
    amplitudes = []
    for x in incident:
        z = ev[0]+(x+.5j*width)/HARTREE2EV
        response = np.linalg.solve(hc-z*np.eye(len(hc)), incoming)
        amplitudes.append(np.einsum('yvc,cx->vyx', dipole, response))
    ref = np.asarray(amplitudes)
    actual = adc_rixs.amplitudes(result, incident, gamma_ev=width, elastic=True)['tensor']
    back = np.einsum('vf,ifyx->ivyx', uv, actual)
    scale = abs(ref).max()
    errors = dict(ground=_error(ground, uv[:, 0]), tensor_relative=_error(ref/scale, back/scale))
    # A dominant Rayleigh line could mask an inaccurate inelastic path.
    # Test the orthogonal complement with its own normalization as well.
    inelastic = ref-np.einsum('v,w,iwyx->ivyx', ground, ground.conj(), ref)
    observed = np.einsum('vf,ifyx->ivyx', uv[:, 1:], actual[:, 1:])
    size = abs(inelastic).max()
    errors['inelastic_relative'] = _error(inelastic/size, observed/size, 2.e-7)

    # An independent second resolvent generates the spectrum in eV
    # without diagonalizing into final states for the line summation.
    # Include Rayleigh scattering and closed channels.
    a = np.array([1., 1j, 2.])/np.sqrt(6.)
    b = np.array([1j, 2., 1.])/np.sqrt(6.)
    pol = np.einsum('y,ivyx,x->iv', b.conj(), ref, a)
    peaks = (ev-ev[0])*HARTREE2EV
    loss = np.r_[0., peaks[1:]+.02, incident.max()+1.]
    half = .125
    expected = np.empty((len(incident), len(loss)))
    for j, y in enumerate(loss):
        z = y+ev[0]*HARTREE2EV+1j*half
        response = np.linalg.solve(z*np.eye(len(hv))-hv*HARTREE2EV, pol.T)
        expected[:, j] = -np.einsum('iv,vi->i', pol.conj(), response).imag/np.pi
    expected *= (ALPHA/HARTREE2EV)**4*incident[:, None]*np.maximum(incident[:, None]-loss, 0.)**3
    signal = adc_rixs.spectrum(result, incident, loss, gamma_ev=width, fwhm_ev=2*half,
                               elastic=True, polarization=(a, b), block_size=2)
    norm = expected.max()
    errors['map_relative'] = _error(expected/norm, signal['total']/norm)
    return errors


def explicit(mf, data, frozen, fit):
    """Signed cross-block dipoles, Pauli SOC and a non-spectral resolvent."""
    e, d, iv, ic, ns = _ordered(mf, data, frozen, fit)
    out = dict(energy=max(_error(e[iv], data.valence.spin_free, 1.e-9),
                          _error(e[ic], data.core.spin_free[1:], 1.e-9)))
    for field in (None, 'scf', 'mp2', 'average'):
        so, mu = _interaction_matrices(mf, frozen, d, field, ns)
        dipole = -mu[:, iv][:, :, ic]
        out['dipole'] = _error(dipole, data.dipoles)
        hv = np.diag(e[iv])+so[np.ix_(iv, iv)]
        hc = np.diag(e[ic])+so[np.ix_(ic, ic)]
        opts = dict(mean_field=field, somf_device=data.valence.metadata['backend']) if field else {
            'method': '1e'}
        result = data.mix(**opts, degeneracy_tol=1.e-11)
        ev, ec = np.linalg.eigvalsh(hv), np.linalg.eigvalsh(hc)
        vals = dict(valence=_error(hv, result['valence_hamiltonian'], 1.e-9),
                    core=_error(hc, result['core_hamiltonian'], 1.e-9),
                    loss=_error(ev[1:]-ev[0], result['valence_energy'], 1.e-9),
                    poles=_error(ec-ev[0], result['core_energy'], 1.e-9))
        x = (ec[0]-ev[0])*HARTREE2EV + np.array([-.23, .07, .61, 2.09])
        vals.update(_resolvent(hv, hc, dipole, result, x, .45))
        out[field or '1e'] = vals
    return out


def argon_space(mf, odd=False):
    """Ar 2p -> first virtual s. Keep either the 3s or 3p valence shell."""
    return tuple(i for i in shell(mf) if i not in ((6, 7, 8) if odd else (5,)))


def controls(gpu):
    for atom, frozen, core, nv, nc, both in (
            ('water', (), (0,), 3, 2, False),
            ('water', (0, 6), (1, 2), 2, 2, True),
            ('argon', (), P_SHELL, 1, 1, False)):
        mf = reference('water') if atom == 'water' else reference(basis='6-31g', atom='Ar 0 0 0')
        if atom == 'argon':
            frozen = argon_space(mf)
        for fit in (False, True):
            parents = roots(mf, frozen, core, nv, nc, gpu=gpu, fit=fit, both=both)
            data = adc_soc_rixs.transitions(*parents, verify_count=False)
            errors = explicit(mf, data, frozen, fit)
            yield dict(source='determinants', molecule=atom, gpu=gpu, frozen=frozen, fit=fit,
                       core_orbitals=core, double_core=both, errors=errors)


def argon(gpu):
    """Even and odd valence parity controls with a closed 2p intermediate shell."""
    mf = reference(basis='6-31g', atom='Ar 0 0 0')
    for odd in (False, True):
        frozen = argon_space(mf, odd)
        parents = roots(mf, frozen, P_SHELL, 1, 1, gpu=gpu)
        data = adc_soc_rixs.transitions(*parents, verify_count=False)
        for scale in (0., 1.):
            result = data.mix(soc_scale=scale, somf_device='gpu' if gpu else 'cpu')
            pole = result['core_energy']*HARTREE2EV
            groups = result['core_groups']
            a, b = result['absorption'], result['emission']
            bright = [g for g in groups if np.linalg.norm(a[list(g)]) > 1.e-7]
            incident = np.array([pole[g[0]] for g in bright])
            tensor = adc_rixs.amplitudes(result, incident, gamma_ev=.4, elastic=True)['tensor']
            elastic, signal = tensor[:, 0], tensor[:, 1:]
            triplet = result['valence_triplet_weight'] > .5
            active = signal[:, triplet]
            net = np.einsum('fcy,cx->fyx', b[triplet], a)
            parallel = abs(signal[:, :, 0, 0])**2
            cross = abs(signal[:, :, 1, 0])**2
            yield dict(source='Ar', gpu=gpu, odd=odd, scale=scale,
                       core_groups=list(map(len, groups)), bright_ev=incident.tolist(),
                       loss_ev=(result['valence_energy']*HARTREE2EV).tolist(),
                       elastic=float(abs(elastic).max()), amplitude=float(abs(signal).max()),
                       symmetric_triplet=float(abs(active+active.swapaxes(-1, -2)).max()),
                       closure=float(abs(net).max()), parallel=parallel.sum(axis=1).tolist(),
                       crossed=cross.sum(axis=1).tolist())


def molecule(gpu, save_maps=None):
    """H2S 2p scan with fixed widths. Use the same valence states for each core window."""
    mf = reference(basis='cc-pvdz', atom='S 0 0 0; H 0 0 1.335; H 1.342 0 -.055')
    settings = dict(gpu=gpu, auxbasis='cc-pvdz-ri')
    valence = [adc_ee.solve(mf, 4, triplet=t, frozen=(0, 1)+P_SHELL, **settings)
               for t in (False, True)]
    incident, loss = np.linspace(167., 172., 101), np.linspace(4., 15., 221)
    index = int(np.argmin(abs(incident-168.9)))
    device = 'gpu' if gpu else 'cpu'
    for nc in (3, 6, 9):
        start = perf_counter()
        core = [adc_ee.solve(mf, nc, triplet=t, frozen=(0, 1), core_orbitals=P_SHELL,
                             **settings) for t in (False, True)]
        data = adc_soc_rixs.transitions(*valence, *core, verify_count=False)
        old = adc_rixs.analyze(valence[0], core[0])
        opts = dict(gamma_ev=.4, fwhm_ev=.2)
        spin_free = adc_rixs.spectrum(old, incident, loss, **opts)['total']
        for scale in (0., 1.):
            result = data.mix(soc_scale=scale, somf_device=device)
            spectrum = adc_rixs.spectrum(result, incident, loss, **opts)
            signal = spectrum['total']
            if save_maps is not None:
                save_maps.mkdir(parents=True, exist_ok=True)
                path = save_maps/f'h2s-{device}-n{nc}-soc{int(scale)}.npz'
                np.savez_compressed(path, incident_ev=incident, loss_ev=loss,
                                    total=signal, direct=spectrum['direct'],
                                    interference=spectrum['interference'], **opts)
            x, y = np.unravel_index(signal.argmax(), signal.shape)
            line = adc_rixs.amplitudes(result, [incident[index]], gamma_ev=.4)
            intensity = (abs(line['tensor'][0])**2).sum(axis=(1, 2))
            intensity *= np.maximum(incident[index]-line['final_ev'], 0.)**3
            fraction = intensity @ result['valence_triplet_weight']/intensity.sum()
            diff = float(abs(signal-spin_free).max()/spin_free.max())
            if scale == 0.:
                _error(np.array([diff, fraction]), np.zeros(2), 1.e-8)
            yield dict(source='H2S', gpu=gpu, scale=scale, core=nc,
                       windows=[r.window_sizes for r in valence+core],
                       ground_shift_ev=float(result['ground_shift']*HARTREE2EV),
                       first_pole_ev=float(result['core_energy'][0]*HARTREE2EV),
                       peak_ev=[float(incident[x]), float(loss[y])], peak=float(signal[x, y]),
                       scan_area=float(np.trapezoid(signal[index], loss)),
                       interference_area=float(np.trapezoid(spectrum['interference'][index], loss)),
                       triplet_fraction=float(fraction), relative_change=diff,
                       seconds=perf_counter()-start)


def _adcc(mf, data, fit):
    """Independent adcc M=0, M=-1 operators and Cartesian spin recoupling.

    Only prefix CVS holes and isolated spatial parents are used. Each
    spatial sign is fixed by its own ground transition before any SOC
    or RIXS operator is formed. The sign for M=-1 follows spin lowering.
    """
    import adcc
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    from .adc_core_valence import adcc_embed, adcc_states
    from .adc_soc import _integrals, _phase, _spin_flip

    fields = (data.valence, data.core)
    eri = _fit(mf.mol, fit)
    ncvs = len(data.core.metadata['core_orbitals'])
    z = _integrals(mf, mf.make_rdm1())
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    out = dict(version=adcc.__version__, ground_density=0., spin_flip=0., energy=0.)
    excitations, signs, ground, solvers, references = [], [], [], [], []

    def ao(dm, ref):
        return np.array([x.to_ndarray() for x in dm.to_ao_basis(ref)])

    def pair(u, w, mp):
        return ao(state2state_transition_dm('adc2', mp, u, w), mp.reference_state)

    for spin in (0, 1):
        indices = [np.array([i for i, (_, s, m) in enumerate(p.labels)
                             if i and s == spin and m == 0])
                   for p in fields]
        holes = data.core.metadata['core_orbitals']
        spec = dict(core_orbitals=(holes, holes) if spin else holes, multiplicity=2*spin+1,
                    include_double_core=data.core.metadata['include_double_core'],
                    valence_energy=indices[0], core_energy=indices[1])
        val, core, v, c, mp = adcc_states(mf, spec, eri=eri)
        excitations.append((v, c))
        solvers.append((val, core))
        references.append(mp)
        signs.append([])
        ground.append([])
        for p, idx, solver in zip(fields, indices, (val, core), strict=True):
            out['energy'] = max(out['energy'], _error(solver.excitation_energy,
                                                       p.spin_free[idx], 1.e-8))
            a = np.array([ao(dm, solver.reference_state) for dm in solver.transition_dm])
            b = np.array([p.density(0, i)[[0, 1], [0, 1]] for i in idx])
            sign = np.array([_phase(x, y) for x, y in zip(a, b, strict=True)])
            signs[-1].append(sign)
            aligned = a*sign[:, None, None, None]
            ground[-1].append(aligned)
            out['ground_density'] = max(out['ground_density'], _error(aligned, b, 2.e-7))

    # A scalar dipole conserves spin and its projection. Measure both
    # spin-conserving paths with the external M=0 transition operator.
    dipole = np.zeros_like(data.dipoles)
    vs, cs = map(len, excitations[0])
    dipole[:, 0, :cs] = np.einsum('xpq,cqp->xc', r, ground[0][1].sum(axis=1))
    for spin, (v, c) in enumerate(excitations):
        for i, u in enumerate(v):
            for j, w in enumerate(c):
                dm = pair(u, w, references[spin]).sum(axis=0)*signs[spin][0][i]*signs[spin][1][j]
                moment = np.einsum('xpq,qp->x', r, dm)
                if spin:
                    row, col = 1+vs+3*i, cs+3*j
                    dipole[:, row:row+3, col:col+3] = moment[:, None, None]*np.eye(3)
                else:
                    dipole[:, i+1, j] = moment
    out['dipole'] = _error(dipole, data.dipoles, 2.e-7)
    lower = [_spin_flip(mf, len(excitations[1][k]), ncvs if not k else 0,
                        eri, ncvs=ncvs if k else 0) for k in range(2)]
    _, converted, mp_flip = adcc_embed(mf.to_uhf(), lower[0], lower[1])
    up = np.diag(np.sqrt([2., 2.]), 1)
    spin_ops = np.array([.5*(up+up.T), -.5j*(up-up.T), np.diag([1., 0., -1.])])
    blocks = []
    for k, excited in enumerate(solvers[1]):
        sf, tf = excitations[0][k], excitations[1][k]
        ns = len(sf)+int(k == 0)
        hf = np.diag(np.r_[np.zeros(int(k == 0)), solvers[0][k].excitation_energy,
                           excited.excitation_energy.repeat(3)]).astype(complex)
        flip = lower[k]
        out['spin_flip'] = max(out['spin_flip'], _error(flip.excitation_energy,
                                                         excited.excitation_energy, 1.e-8))
        phases = []
        for i, state in enumerate(tf):
            rows = slice(ns+3*i, ns+3*i+3)
            for j in range(ns):
                if not j and k == 0:
                    dm = ground[1][k][i].transpose(0, 2, 1)
                else:
                    col = j-int(k == 0)
                    dm = pair(state, sf[col], references[0])*signs[1][k][i]*signs[0][k][col]
                x, y, zz = .5*np.einsum('xpq,qp->x', z, dm[0]-dm[1])
                hf[rows, j] = [-(1j*x+y)/np.sqrt(2.), 1j*zz, (1j*x-y)/np.sqrt(2.)]
                hf[j, rows] = hf[rows, j].conj()
            # Match the separately solved M=-1 triplet by lowering M=0.
            a = excited.excitation_vector[i].ph.to_ndarray()
            o, w = np.array(a.shape)//2
            lowered = (a[:o, :w]-a[o:, w:])/np.sqrt(2.)
            other = flip.excitation_vector[i].ph.to_ndarray()[:o, w:]
            phases.append(signs[1][k][i]*_phase(lowered, other))
        vectors, ref = (converted, mp_flip) if k else (flip.excitation_vector, flip.ground_state)
        for i, u in enumerate(vectors):
            for j, w in enumerate(vectors):
                dm = pair(u, w, ref)*phases[i]*phases[j]
                h = .5j*np.einsum('xpq,qp,xmn->mn', z, dm[1]-dm[0], spin_ops)
                hf[ns+3*i:ns+3*i+3, ns+3*j:ns+3*j+3] += h
        blocks.append(hf)
    hv, hc = blocks
    result = data.mix(somf_device=data.valence.metadata['backend'], degeneracy_tol=1.e-11)
    out['valence'] = _error(hv, result['valence_hamiltonian'], 1.e-8)
    out['core'] = _error(hc, result['core_hamiltonian'], 1.e-8)
    x = np.linalg.eigvalsh(hc)[0]*HARTREE2EV+np.array([-.13, .09, 1.7, 3.5])
    out.update(_resolvent(hv, hc, dipole, result, x, .45))
    return out


def external(gpu):
    for basis, n in (('sto-3g', 2), ('cc-pvdz', 3)):
        mf = reference(basis=basis)
        for fit in (False, True):
            parents = roots(mf, (), (0,), n, n, gpu=gpu, fit=fit)
            data = adc_soc_rixs.transitions(*parents, verify_count=False)
            yield dict(source='adcc', molecule='water', basis=basis, gpu=gpu,
                       fit=fit, roots=n, errors=_adcc(mf, data, fit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--argon', action='store_true')
    mode.add_argument('--molecule', action='store_true')
    mode.add_argument('--adcc', action='store_true')
    parser.add_argument('--save-maps', type=Path, help='folder for H2S scan arrays in NPZ format')
    args = parser.parse_args()
    if args.save_maps is not None and not args.molecule:
        parser.error('--save-maps requires --molecule')
    if args.molecule:
        rows = molecule(args.gpu, args.save_maps)
    elif args.argon:
        rows = argon(args.gpu)
    else:
        rows = external(args.gpu) if args.adcc else controls(args.gpu)
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
