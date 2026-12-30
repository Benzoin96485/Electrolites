"""Independent CC2 beta, derivatives and device controls."""
import argparse
import itertools
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from benchmarks._cc2_quadratic_determinants import Quadratic
from benchmarks.cc2_response import defect, molecule
from benchmarks.ccsdtq_orca import CASES, reference
from electrolites.cc2_quadratic import hyperpolarizability, polarizability_derivative
from electrolites.cc2_response import CC2

CASES_QR = ('h4', 'water', 'nh2', 'ch2')
PAIRS = [(0., 0.), (.071, .071), (.13j, .07j), (.072+.013j, .05+.01j)]


def atom_pair():
    """One-electron HeH(2+) in a polarized basis with no inversion symmetry."""
    mol = gto.M(atom='He 0 0 0; H .3 .5 .6', charge=2, spin=1,
                basis='6-31g**', verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-13)


def one_electron(mf, u, v):
    """Explicit spectral sum and derivatives independent of the CC equations."""
    c, e = mf.mo_coeff[0], mf.mo_energy[0]
    op = c.T @ mf.mol.intor('int1e_r') @ c
    gap = e[1:]-e[0]
    d = op[:, 0, 1:]
    mid = op[:, 1:, 1:]-op[:, 0, 0, None, None]*np.eye(len(gap))
    freq = (-u-v, u, v)
    axes = np.array([[-1, -1], [1, 0], [0, 1]])
    beta = np.zeros((3,)*3, dtype=complex)
    deriv = np.zeros((2, 3, 3, 3), dtype=complex)
    for i, j, k in itertools.permutations(range(3)):
        a, b = 1/(gap+freq[i]), 1/(gap-freq[k])
        p = np.argsort((i, j, k))
        beta -= np.einsum('in,jnm,km->ijk', d*a, mid, d*b).transpose(p)
        for r in range(2):
            da, db = -axes[i, r]*a*a, axes[k, r]*b*b
            deriv[r] -= (np.einsum('in,jnm,km->ijk', d*da, mid, d*b)
                         + np.einsum('in,jnm,km->ijk', d*a, mid, d*db)).transpose(p)
    alpha = (d*(1./(gap-u)+1./(gap+u))) @ d.T
    da = (d*(1./(gap-u)**2-1./(gap+u)**2)) @ d.T
    return beta, deriv[0], deriv[1], alpha, da


def spectrum(gpu=False):
    mf = atom_pair()
    q = CC2(mf, tol=1.e-10, device='gpu' if gpu else 'cpu')
    for u, v in PAIRS:
        exact = one_electron(mf, u, v)
        beta = hyperpolarizability(q, (u, v), derivatives=True)
        alpha = polarizability_derivative(q, u)
        val = (beta['beta'], beta['dbeta_du'], beta['dbeta_dv'], alpha['alpha'], alpha['dalpha_dz'])
        yield dict(pair=str((u, v)), errors=[float(abs(x-y).max()) for x, y in zip(exact, val)])


def poles():
    """Check a coupled pole and a repeated bare gap of the H4 cluster."""
    from electrolites.cc_triples import IterativeCC
    mf = reference('h4')
    q = CC2(mf, tol=1.e-10)
    d = Quadratic(mf)
    root = IterativeCC(mf, 'cc2').run().excitation_energies(1, conv_tol=1.e-11)[0][0]
    for width in (.05, .02, .01, .005, .002, .001):
        pair = ((root+1j*width)/2,)*2
        a = hyperpolarizability(q, pair, derivatives=True)
        b = d.beta(*pair)
        yield dict(root=root, width=width, maximum=abs(a['beta']).max(),
                   error=abs(a['beta']-b).max(), du=abs(a['dbeta_du']).max(),
                   residual=a['residual'])
    w, other = q.cc.direct.gap[0], .014
    same = abs(q.cc.direct.gap-w) < 1.e-10
    val = hyperpolarizability(q, (w, other), derivatives=True)
    steps = [2.e-7, 1.e-7]
    diff = [(d.beta(w+h, other)-d.beta(w-h, other))/(2*h) for h in steps]
    diff.append((4*diff[1]-diff[0])/3)
    du = val['dbeta_du']
    yield dict(gap=w, multiplicity=int(same.sum()),
               right_coupling_rank=int(np.linalg.matrix_rank(q.cc.direct.b[:, same])),
               left_coupling_rank=int(np.linalg.matrix_rank(q.cc.direct.c[same])),
               unfolded=w in val['unfolded_shifts'], du=abs(du).max(), steps=steps,
               residual=val['residual'], relative=[abs(x-du).max()/abs(du).max() for x in diff])


def compare(name, basis, fit, gpu=False, krylov=False, fresh=False):
    mf = molecule(name, basis)
    ref = None
    for backend in (['cpu', 'gpu'] if gpu else ['cpu']):
        for solver in (['direct', 'krylov'] if krylov else ['direct']):
            for new in ([False, True] if fresh and backend == 'gpu' and solver == 'direct'
                        else [False]):
                start = molecule(name, basis, gpu=True) if new else mf
                t = perf_counter()
                q = CC2(start, device=backend, solver=solver, auxbasis=fit, frozen=1, tol=1.e-9)
                setup = perf_counter()-t
                t = perf_counter()
                result = hyperpolarizability(q, PAIRS, derivatives=True)
                elapsed = perf_counter()-t
                slope = polarizability_derivative(q, [0., .071, .13j, .072+.013j])
                tensors = [result['beta'], result['dbeta_du'], result['dbeta_dv'],
                           slope['alpha'], slope['dalpha_dz']]
                if ref is None:
                    ref = tensors
                errors = np.array([abs(x-y).max() for x, y in zip(tensors, ref)])
                yield dict(name=name, basis=basis, fit=fit, solver=solver, backend=q.backend,
                           fresh=new, setup=setup, beta_seconds=elapsed,
                           max_beta=abs(tensors[0]).max(), max_du=abs(tensors[1]).max(),
                           residual=result['residual'], alpha_error=float(errors[3]),
                           beta_error=float(errors[0]), dbeta_error=float(max(errors[1:3])),
                           dalpha_error=float(errors[4]))


def dense(name, fit=None, *, refine=True):
    mf = reference(name)
    if refine:
        best = mf.copy()
        for _ in range(40):
            if defect(mf) < 1.e-13:
                break
            mf.mo_energy, mf.mo_coeff = mf.eig(mf.get_fock(), mf.get_ovlp())
            if defect(mf) < defect(best):
                best = mf.copy()
        mf = best
        mf.e_tot = mf.energy_tot()
    frozen = CASES[name][3]
    return (CC2(mf, frozen=frozen, auxbasis=fit, tol=1.e-10),
            Quadratic(mf, frozen=frozen, auxbasis=fit), defect(mf))


def fields(q, d, full=False):
    """Check beta against independent third energy and first alpha differences."""
    axis = np.array([.37, -.41, .83])
    axis /= np.linalg.norm(axis)
    shifts = [0., .052+.012j]
    beta = hyperpolarizability(q, [(z, 0.) for z in shifts])['beta']
    target = np.einsum('ijk,i,j,k', beta[0], axis, axis, axis).real
    e_steps = [.006, .003]
    delta = [d.energy(h*axis)-d.energy(-h*axis) for h in (2*e_steps[0], *e_steps)]
    ene = [-(delta[k]-2*delta[k+1])/(2*h**3) for k, h in enumerate(e_steps)]
    ene.append((4*ene[1]-ene[0])/3)
    axes = np.eye(3) if full else np.array([axis])
    expected = np.einsum('nijk,dk->dnij', beta, axes)
    steps = [.002, .001]
    alpha = [np.stack([(d.alpha_in_field(h*a, shifts)-d.alpha_in_field(-h*a, shifts))/(2*h)
                       for a in axes]) for h in steps]
    alpha.append((4*alpha[1]-alpha[0])/3)
    return dict(energy_target=target, energy_steps=e_steps, energy_derivative=ene,
                energy_error=abs(np.array(ene)-target).tolist(), field_steps=steps,
                alpha_error=abs(np.array(alpha)-expected).max(axis=(1, 3, 4)).tolist())


def third_terms(q, d):
    """Test the G sign with three identical static z-directed responses."""
    from benchmarks._cc2_quadratic_determinants import _second
    from electrolites import cc2_quadratic as qr
    c = q.cc
    response = c.solve(q.xi, [0j], *q._settings)[0][0j][2]
    x = qr._Direction(c, response, None)
    _, vo, m, _ = qr._pair(c, x, x)
    g1 = 3*qr._dot(x.g, m)
    g2 = 3*qr._dot(x.z, vo)
    _, _, singles = d._leg(0.)
    z = singles[2]
    col = _second(d.hhat, z, z, z[:, 0])-z @ _second(d.hhat, z, z)
    return dict(singles=g1, doubles=g2, commutator_singles=d.upper @ col,
                commutator_doubles=d.doubles @ col)


def slopes(q, d, pair=(.072+.013j, .05+.01j)):
    """Compare analytic frequency derivatives with real and imaginary increments."""
    u, v = pair
    beta = hyperpolarizability(q, pair, derivatives=True)
    alpha = polarizability_derivative(q, u)
    def probes(h):
        a = (d.response(u+h)-d.response(u-h))/(2*h)
        b = (d.beta(u+h, v)-d.beta(u-h, v))/(2*h)
        c = (d.beta(u, v+h)-d.beta(u, v-h))/(2*h)
        return a, b, c

    target = alpha['dalpha_dz'], beta['dbeta_du'], beta['dbeta_dv']
    errors = {}
    for name, step in [('real', .0002), ('imag', .0002j)]:
        rows = []
        for coarse, fine, exact in zip(probes(step), probes(step/2), target):
            rows.append([float(abs(candidate-exact).max())
                         for candidate in (coarse, fine, (4*fine-coarse)/3)])
        errors[name] = rows
    return dict(maximum=[float(abs(x).max()) for x in target], errors=errors)


def controls(name, fit=None, field=False, slope=False, refine=True):
    q, d, fock = dense(name, fit, refine=refine)
    result = hyperpolarizability(q, PAIRS)
    ref = np.stack([d.beta(*p) for p in PAIRS])
    data = dict(case=name, fit=fit, fock=fock, third=third_terms(q, d),
                error=abs(result['beta']-ref).max(),
                maximum=abs(ref).max(), energy=abs(q.e_tot-d.e_tot))
    if field:
        data.update(fields=fields(q, d, full=True))
    if slope:
        data.update(slopes=slopes(q, d))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--poles', action='store_true')
    group.add_argument('--spectrum', action='store_true')
    group.add_argument('--compare', nargs='+', choices=('water', 'nh2'))
    group.add_argument('--dense', nargs='+', choices=CASES_QR, default=CASES_QR)
    for arg in ('gpu', 'krylov', 'fresh', 'fields', 'slopes', 'unrefined'):
        parser.add_argument('--'+arg, action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--auxbasis')
    args = parser.parse_args()
    if args.poles:
        if args.gpu:
            parser.error('the independent determinant pole check runs on CPU')
        for row in poles():
            print(json.dumps(row), flush=True)
    elif args.spectrum:
        for row in spectrum(args.gpu):
            print(json.dumps(row), flush=True)
    elif args.compare:
        for name in args.compare:
            for row in compare(name, args.basis, args.auxbasis, args.gpu, args.krylov, args.fresh):
                print(json.dumps(row), flush=True)
    else:
        if args.gpu or args.krylov or args.fresh or args.basis != 'sto-3g':
            parser.error('use --compare for solver options or --spectrum for one electron')
        for name in args.dense:
            data = controls(name, args.auxbasis, args.fields, args.slopes, not args.unrefined)
            print(json.dumps(data), flush=True)


if __name__ == '__main__':
    main()
