"""Track two ORCA 7 CI-ct states, probe the correlation pair potential separately."""
import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

from benchmarks.ct_mcpdft_df import CASES, mesh, reference
from benchmarks.ct_mcpdft_gradient_orca import differences
from benchmarks.ct_mcpdft_ri_orca import deck, execute, extract
from electrolites import _ct_partials, ct_mcpdft
from electrolites._ct_partials import partials
from electrolites.ct_mcpdft_grad import ci_response

DATA = Path(__file__).with_name('data') / 'ct_mcpdft_ci_orca7.json'
NAMES = ('CI-ctLDA', 'CI-ctPBE', 'CI-ctPBE0')
STEP = .01


def probes():
    for name in NAMES:
        for i in range(-2, 3):
            yield f'{name}_{i}', name, 4.4 + STEP*i


def collect(path, name, radius):
    record = extract(path, name, 'exact', radius)
    text = (path / 'job.out').read_text()
    xc = name[3:].removesuffix('0')
    hf = 25 if name.endswith('0') else 0
    checks = {
        'exchange DFT functional': xc, 'correlation DFT functional': xc,
        'percentage of HF exchange': f'{hf:.5f}',
        'percentage of exchange functional': f'{100-hf:.5f}',
        'percentage of correlation functional': '100.00000',
        'CI states using the linearized model': 'on',
    }
    settings = re.sub(r' +', ' ', text)
    if any(f'{key} ... {val}\n' not in settings for key, val in checks.items()):
        raise ValueError(f'unexpected CI-ct settings at {path}')
    return record


def load():
    data = json.loads(DATA.read_text())
    records = data['probes']
    if (data['version'] != '7.0.0' or set(records) != {p for p, _, _ in probes()}):
        raise ValueError('unexpected ORCA metadata')
    for key, name, radius in probes():
        p = records[key]
        if (p['deck'] != deck(name, 'exact', radius)
                or len(p['roots']) != 2 or not np.isfinite(p['roots']).all()
                or not 0. <= p['orbital_norm'] < 1.e-8):
            raise ValueError(f'unexpected archived control {key}')
    return {name: [records[f'{name}_{i}'] for i in range(-2, 3)] for name in NAMES}


def ensemble_spectrum(mc, grids, step=2.e-6, *, functional='ctPBE'):
    """Reconstruct the 3x3 singlet Hamiltonian from nonlinear energies alone.

    Approach the two-state ensemble from inside the density cone along
    six positive directions. This avoids derivatives of any translated
    functional, linear-response CI code and indefinite trial densities.
    """
    from pyscf.fci import direct_spin1

    if mc.ncas != 2 or tuple(mc.nelecas) != (1, 1):
        raise ValueError('the singlet controls require CAS(2,2)')
    hyb = {'ctPBE': 0., 'ctPBE0': .25}[functional]
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, 2, (1, 1))
    mo = mc.mo_coeff
    core, act = mo[:, :mc.ncore], mo[:, mc.ncore:mc.ncore+2]
    h = mc.get_hcore()

    def energy(d1, d2):
        dm = 2*core@core.T + act@d1@act.T
        j, k = mc.get_jk(mc.mol, dm)
        x, c, *_ = ct_mcpdft.on_top_xc(mc, mo, d1, d2, grids, 'PBE')
        return mc.energy_nuc() + np.sum(dm*(h+.5*j-.25*hyb*k)) + (1.-hyb)*x + c

    baseline = energy(dm1, dm2)

    def diagonal(vec):
        d1, d2 = direct_spin1.make_rdm12(vec, 2, (1, 1))

        def along(t):
            return energy(dm1+t*(d1-dm1), dm2+t*(d2-dm2))-baseline

        # Third-order one-sided derivative of E[(1-t)P + t |v><v|].
        return baseline + (18*along(step)-9*along(2*step)+2*along(3*step))/(6*step)

    basis = np.array([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]],
                      [[0., 2**-.5], [2**-.5, 0.]]])
    ham = np.diag([diagonal(vec) for vec in basis])
    for i, j in zip(*np.triu_indices(3, 1)):
        x = diagonal((basis[i]+basis[j])/np.sqrt(2.))
        ham[i, j] = ham[j, i] = x-.5*(ham[i, i]+ham[j, j])
    return np.linalg.eigvalsh(ham)


def control(mc, grids, omit=None, *, printed=False, functional='ctPBE'):
    """Diagnostic perturbations of the effective potential only.

    The correlation energy at the average remains unchanged. The
    linearization constant is always recomputed with the same potential.
    """
    pw = _ct_partials._pw

    def table(rs, a, *args):
        coefficients = {.0310907: .031091, .01554535: .015545, .0168869: .016887}
        return pw(rs, coefficients[a], *args)

    def derivative(n, sigma, r, xc, *_):
        if printed:
            # mu and beta multiply sigma throughout their respective
            # functionals. Apply both chain rules to the changed potential.
            beta = _ct_partials._BETA
            sx, sc = .21951/(beta*np.pi**2/3), .066725/beta
            x = list(partials(n, sx*sigma, r, xc)[0])
            with patch.object(_ct_partials, '_pw', table):
                c = list(partials(n, sc*sigma, r, xc)[1])
            x[2] *= sx
            c[2] *= sc
        else:
            x, c = partials(n, sigma, r, xc)
        if omit in ('pair', 'ratio'):
            c = list(c)
            if omit == 'pair':
                # Preserve the n partial at fixed Pi while zeroing the Pi partial.
                c[1] -= 2*r*c[3]/n
            c[3] = np.zeros_like(c[3])
        return x, c

    original = ct_mcpdft.on_top_xc

    def potential(*args, **kwargs):
        integrals, u, w = original(*args, **kwargs)
        if omit == 'two':
            w -= original(*args, **dict(kwargs, scale_x=0.))[2]
        return integrals, u, w

    with patch.object(ct_mcpdft, 'energy_derivatives', derivative), \
            patch.object(ct_mcpdft, 'on_top_xc', potential):
        return ct_mcpdft.ci_energies(mc, functional, grids, hybrid='spinfree')[0]


def compare(level=4, device='cpu'):
    data = load()
    center = reference(**CASES['sa'])
    grids = mesh(center.mol, level, build=True)
    for name, pts in data.items():
        for i in range(2):
            r = ci_response(center, name[3:], i, grids, hybrid='spinfree', device=device)
            outside = 1 - sum(np.vdot(r.ci_vector, v)**2 for v in center.ci)
            print(name, i, 'weight outside average', outside)
            print('energy residual', r.e_tot-pts[2]['roots'][i])
            print('slope residuals', r.gradient([1])[0, 2]-differences(pts, i, STEP))
        if name != 'CI-ctLDA':
            print('ensemble energy reconstruction errors',
                  ensemble_spectrum(center, grids, functional=name[3:]) - r.ci_energies)
            diagnose(name[3:], pts, center, grids, level)


def diagnose(functional, records, center, grids, level):
    models = {(name, False): [] for name in (None, 'pair', 'ratio', 'two')}
    models.update({(name, True): [] for name in (None, 'ratio')})
    cas = []
    for j, record in enumerate(records):
        radius = 4.4+(j-2)*STEP
        mc = center if j == 2 else reference(
            **dict(CASES['sa'], atom=f'Li 0 0 0; H 0 0 {radius}'), previous=center)
        cas.append(mc.e_tot - record['final'])
        g = grids if j == 2 else mesh(mc.mol, level, build=True)
        for (omit, printed), residual in models.items():
            values = control(mc, g, omit, printed=printed, functional=functional)
            residual.append(dict(roots=values-record['roots']))
    print('max CASSCF residual', max(abs(np.asarray(cas))))
    for (omit, printed), pts in models.items():
        print('omitted', omit, 'printed', printed, 'energies at center', pts[2]['roots'])
        print('slope residuals', [float(differences(pts, k, STEP)[-1]) for k in range(2)])


def transfer(system, level=4):
    """Apply the same two interventions to previously archived def2-SVP systems."""
    from benchmarks.cas_srdft import DATA as prior, casscf

    mc = casscf(system).run()
    if not mc.converged:
        raise RuntimeError('prior CASSCF failed')
    grids = mesh(mc.mol, level, build=True)
    for record in prior['on_top']:
        name = record['functional']
        if system != record['system'] or record['mu'] is not None or name not in NAMES[1:]:
            continue
        print(system, name)
        for omit, printed in ((None, False), ('ratio', False), ('ratio', True)):
            values = control(mc, grids, omit, printed=printed, functional=name[3:])
            print('omitted', omit, 'printed', printed, 'energies', values-record['states'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--run', type=Path)
    task.add_argument('--collect', type=Path)
    task.add_argument('--transfer', choices=['n2', 'o2', 'c2h4'])
    parser.add_argument('--level', type=int, default=4)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.run:
        args.run.mkdir()
        for key, name, radius in probes():
            execute(args.run / key, deck(name, 'exact', radius))
    elif args.collect:
        rec = {key: collect(args.collect / key, name, radius)
               for key, name, radius in probes()}
        DATA.write_text(json.dumps(dict(version='7.0.0', probes=rec), indent=2) + '\n')
    elif args.transfer:
        transfer(args.transfer, args.level)
    else:
        compare(args.level, 'gpu' if args.gpu else 'cpu')
