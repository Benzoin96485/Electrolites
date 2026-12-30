"""Independent ORCA 7.0.0 LiH, N2 and NH2 scans for ct-MC-PDFT gradients."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

DATA = Path(__file__).with_name('data') / 'ct_mcpdft_gradient_orca7.json'
STEP = .01
SCANS = {
    'lda': ('lih', 'ctLDA', 1, 'RefGrid'),
    'pbe': ('lih', 'ctPBE', 1, 'RefGrid'),
    'pbe0': ('lih', 'ctPBE0', 1, 'RefGrid'),
    'sa': ('sa', 'ctPBE', 2, 'RefGrid'),
    'lda3': ('lih', 'ctLDA', 1, 'DefGrid3'),
    'pbe3': ('lih', 'ctPBE', 1, 'DefGrid3'),
    'n2': ('n2', 'ctPBE', 1, 'RefGrid'),
    'n2rot': ('n2rot', 'ctPBE', 1, 'RefGrid'),
    'nh2': ('nh2', 'ctPBE', 1, 'RefGrid'),
    'nh2-large': ('nh2-large', 'ctPBE', 1, 'RefGrid'),
}


def geometry(case, k):
    """Move the second atom along z, or the tilted N2 bond, in bohr."""
    h = STEP*k
    if case in ('lih', 'sa'):
        return '6-31G', 2, 1, f' Li 0 0 0\n H 0 0 {4.4+h:.9f}'
    if case == 'n2':
        return '6-31G', 6, 1, f' N 0 0 0\n N 0 0 {2.2+h:.9f}'
    if case == 'n2rot':
        r = 2.2+h
        return '6-31G', 6, 1, f' N 0 0 0\n N 0 {.6*r:.9f} {.8*r:.9f}'
    basis, active = {'nh2': ('STO-3G', 3), 'nh2-large': ('cc-pVDZ', 5)}[case]
    return basis, active, 2, f' N 0 0 0\n H 0 1.6 {1.15+h:.9f}\n H 0 -1.6 1.1'


def deck(name, k):
    case, f, nr, grid = SCANS[name]
    basis, active, mult, xyz = geometry(case, k)
    return f"""! TRAH Def2-QZVPP/C {basis} VeryTightSCF {f} NoFrozenCore Bohrs NoRI {grid}
%casscf
 nel {active}
 norb {active}
 mult {mult}
 nroots {nr}
 maxiter 300
 ETol 1e-14
 GTol 1e-9
end
* xyz 0 {mult}
{xyz}
*
"""


def run(where, name):
    orca = shutil.which('orca')
    if not orca:
        raise RuntimeError('put orca on PATH')
    offsets = [-2, -1, 0, 1, 2] + ([-.5, .5] if name == 'n2' else [])
    for k in offsets:
        d = where / f'{name}_{k}'
        d.mkdir()
        (d / 'job.inp').write_text(deck(name, k))
        with (d / 'job.out').open('w') as out:
            subprocess.run([orca, 'job.inp'], cwd=d, stdout=out, stderr=subprocess.STDOUT,
                           check=True)
        print(d, flush=True)


def extract(where, name, k):
    _, f, nr, grid = SCANS[name]
    path = where / f'{name}_{k}'
    text = (path / 'job.out').read_text()
    if ((path / 'job.inp').read_text() != deck(name, k)
            or 'Program Version 7.0.0 ' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or 'CASSCF CONVERGED AFTER' not in text or '(TRAH MAcro)' not in text
            or not re.search(r'final CI\s+\.\.\. MCPDFT', text)
            or not re.search(r'complex continuation of OTPD XC functionals\s+\.\.\. on', text)):
        raise ValueError(f'unexpected input, method or failure in {path}')
    angular = int(re.search(r'AngularGrid\s+\.\.\. +(\d+)', text)[1])
    ex = float(re.search(r'percentage of HF exchange\s+\.\.\. +(\S+)', text)[1])
    if angular != (7 if grid == 'RefGrid' else 6) or ex != (25. if f == 'ctPBE0' else 0.):
        raise ValueError(f'unexpected grid or hybrid in {path}')
    geom = re.findall(r'(-\d+\.\d+)\s+([0-9.e+-]+)\s+.*?\([^)]*MAcro\)', text)
    residual = float(geom[-1][1])
    npoints = int(re.search(r'Total number of grid points\s+\.\.\. +(\d+)', text)[1])
    cas = float(re.search(r'Final CASSCF energy\s+:\s+(\S+)', text)[1])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
    section = text.split('MCPDFT STATES FOR BLOCK')[1].split('DENSITY MATRIX')[0]
    roots = re.findall(r'ROOT\s+(\d+):\s+E=\s+(-[\d.]+) Eh', section)
    if ([int(i) for i, _ in roots] != list(range(nr))
            or not 0. <= residual <= 1.e-8 or not abs(final - cas) < 1.e-9):
        raise ValueError(f'unconverged or unexpected energy table in {path}')
    return dict(grad_norm=residual, npoints=npoints, final=final,
                cas=cas, roots=[float(e) for _, e in roots])


def collect(where):
    scans = {}
    for name in SCANS:
        points = [extract(where, name, k) for k in (-2, -1, 0, 1, 2)]
        scans[name] = dict(center_input=deck(name, 0), points=points)
        if name == 'n2':
            scans[name]['half_step'] = [extract(where, name, k) for k in (-.5, .5)]
    data = dict(version='7.0.0', step_bohr=STEP, scans=scans)
    DATA.write_text(json.dumps(data, indent=2) + '\n')


def load():
    d = json.loads(DATA.read_text())
    if (d['version'] != '7.0.0' or d['step_bohr'] != STEP
            or set(d['scans']) != set(SCANS)):
        raise ValueError('unexpected ORCA metadata')
    for name, scan in d['scans'].items():
        pts = scan['points']
        extra = scan.get('half_step', [])
        if (scan['center_input'] != deck(name, 0) or len(pts) != 5
                or len(extra) != (2 if name == 'n2' else 0)
                or any(len(p['roots']) != SCANS[name][2] or not 0. <= p['grad_norm'] <= 1.e-8
                       or not abs(p['final']-p['cas']) < 1.e-9
                       or not np.isfinite(p['roots']).all() for p in pts + extra)):
            raise ValueError('unexpected ORCA energies')
    return d['scans']


def differences(points, state, step=STEP):
    e = [p['roots'][state] for p in points]
    d, h = (e[4]-e[0])/(4*step), (e[3]-e[1])/(2*step)
    return np.array([d, h, (4*h-d)/3])


# Rounded PySCF CASSCF orbitals for the longer N-H bond of this STO-3G
# geometry. A fresh unconstrained solve follows symmetric S-orthogonalization.
_NH2_PAIR = [
    [1., -.2,  .1, -.1, 0., -.1,  .1],
    [0.,  .8, -.6,  .1, 0.,  .7, -.7],
    [0.,  0.,  0.,  0., 1.,  0.,  0.],
    [0., -.3, -.3,  .4, 0.,  .7,  .8],
    [0.,  0.,  .7,  .5, 0.,  .6, -.5],
    [0., -.1,  0.,  .6, 0., -1.2, -.1],
    [0.,  .3,  .4, -.1, 0., -.1, 1.2],
]


def _pair_weights(mc):
    """Active projector populations on the two hydrogen 1s functions."""
    lam, u = np.linalg.eigh(mc._scf.get_ovlp())
    basis = (u * np.sqrt(lam)) @ u.T
    act = mc.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
    return np.sum((basis[-2:] @ act)**2, axis=1)


def _reference(case, k=0, previous=None):
    from benchmarks.ct_mcpdft_gradient import reference

    basis, a, mult, xyz = geometry(case, k)
    initial = _NH2_PAIR if case == 'nh2' and previous is None else None
    mc = reference(xyz, basis, a, a, spin=mult-1, nroots=2 if case == 'sa' else 1,
                   previous=previous, initial_mo=initial, refine=True)
    if case == 'nh2':
        h1, h2 = _pair_weights(mc)
        if not (h1 > .9 and h2 < .1):
            raise RuntimeError(f'NH2 active pair changed bonds ({h1:.5f}, {h2:.5f})')
    return mc


def compare(level=5, device='cpu'):
    from benchmarks.ct_mcpdft_gradient import mesh, response

    scans = load()
    for case in dict.fromkeys(v[0] for v in SCANS.values()):
        mc = _reference(case)
        grids = mesh(mc.mol, level)
        for name, (key, xc, nr, _) in SCANS.items():
            if case != key:
                continue
            for state in range(nr):
                r = response(mc, xc, state, grids, hybrid='spinfree', device=device)
                direction = [0., .6, .8] if case == 'n2rot' else [0., 0., 1.]
                slope = r.gradient([1])[0] @ direction
                pts = scans[name]['points']
                yield (name, state, mc.e_tot-pts[2]['final'], r.e_tot-pts[2]['roots'][state],
                       slope, *(slope - differences(pts, state)))
                if name == 'n2':
                    u, v = scans[name]['half_step']
                    inner = differences([pts[1], u, pts[2], v, pts[3]], state, STEP/2)
                    yield ('n2-half', state, mc.e_tot-pts[2]['final'], r.e_tot-pts[2]['roots'][state],
                           slope, *(slope - inner))


def _pw92_density(n, sigma, r):
    """PBE correlation at printed beta and original PW92 prefactors.

    Independent energy-only control. Keep gamma=(1-ln 2)/pi^2 and all
    other inputs fixed. The three PW92 prefactors come from Table I.
    """
    from electrolites.ct_mcpdft import _lda_c

    beta, gamma = .066725, (1 - np.log(2))/np.pi**2
    rs = (3/(4*np.pi*n))**(1/3)
    z = np.sqrt((1-r).astype(complex))
    y, u = 1+z, r/(1+z)
    phi = .5*(y**(2/3)+u**(2/3)).real
    f = (.5*(y**(4/3)+u**(4/3)).real - 1)/(2**(1/3)-1)
    eps = _lda_c(rs, 1-r, f, 'PW92')
    kf = (3*np.pi**2*n)**(1/3)
    t = beta*sigma*np.pi/(16*gamma*phi**2*kf*n**2)
    g = gamma*phi**3
    ell = np.expm1(-eps/g)
    return n*(eps + g*np.log1p(t*ell*(ell+t)/(ell*ell+ell*t+t*t)))


def coefficient_shift(mc, grids, state):
    """Sequential energy shifts for printed PBE mu, beta and PW92.

    In each *separate* energy density the coefficient multiplies sigma
    everywhere it appears. Rescale sigma to vary one coefficient without
    altering any production parameters, density or orbital.
    """
    from pyscf.dft.numint import eval_ao

    from electrolites import ct_mcpdft as ct

    beta = .06672455060314922
    mu = beta*np.pi**2/3
    d1s, d2 = ct._state(mc, state)
    core = mc.mo_coeff[:, :mc.ncore]
    act = mc.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
    dm = 2*core@core.T + act@d1s.sum(axis=0)@act.T
    shift = np.zeros(3)
    for start in range(0, len(grids.weights), 10000):
        sl = slice(start, start+10000)
        ao = eval_ao(mc.mol, grids.coords[sl], deriv=1)
        v = ao[0] @ dm
        n = (ao[0]*v).sum(axis=1)
        grad = 2*(ao[1:]*v).sum(axis=2)
        ok = n > ct.CUTOFF
        sigma = (grad[:, ok]**2).sum(axis=0)
        nc = 2*((ao[0][ok] @ core)**2).sum(axis=1)
        phi = (ao[0][ok] @ act).T
        n = n[ok]
        pi = .25*nc*(2*n-nc) + .5*np.einsum('pqrs,pg,qg,rg,sg->g', d2, phi, phi,
                                              phi, phi, optimize=True)
        r = 4*pi/n**2
        ex, ec = ct.energy_density(n, sigma, r, 'PBE')
        x = ct.energy_density(n, sigma*(.21951/mu), r, 'PBE')[0]
        c = ct.energy_density(n, sigma*(.066725/beta), r, 'PBE')[1]
        pw = _pw92_density(n, sigma, r)
        shift += np.array([x-ex, c-ec, pw-c]) @ grids.weights[sl][ok]
    return shift


def coefficients(level):
    """Use the same printed coefficients for the scans and the prior archive."""
    from benchmarks import cas_srdft as old
    from benchmarks.ct_mcpdft_gradient import mesh
    from electrolites import ct_mcpdft as ct

    scans = load()
    for case in dict.fromkeys(v[0] for v in SCANS.values()):
        center = _reference(case)
        nr = 2 if case == 'sa' else 1
        samples, cas = [], []
        for k in (-2, -1, 0, 1, 2):
            mc = _reference(case, k, center) if k else center
            cas.append(mc.e_tot)
            g = mesh(mc.mol, level, build=True)
            samples.append([coefficient_shift(mc, g, i) for i in range(nr)])
        samples = np.array(samples)
        for name in (('pbe', 'pbe0') if case == 'lih' else (case,)):
            dc = np.array(cas) - [p['final'] for p in scans[name]['points']]
            print(name, 'max abs CASSCF mismatch', abs(dc).max())
            if not abs(dc).max() < 2.e-8:
                raise RuntimeError('the scan reached a different CASSCF solution')
            for i in range(nr):
                shifts = samples[:, i].copy()
                if name == 'pbe0':
                    shifts[:, 0] *= .75
                slope = (8*(shifts[3]-shifts[1])-(shifts[4]-shifts[0]))/(12*STEP)
                print(name, i, 'energy shifts', shifts[2], 'slope shifts', slope)
    for system in ('n2', 'o2', 'h2', 'c2h4'):
        mc = old.casscf(system).run()
        if not mc.converged:
            raise RuntimeError('CASSCF failed')
        g = mesh(mc.mol, level, build=True)
        for name in ('ctPBE', 'ctPBE0'):
            if system != 'c2h4':
                values = [v['e_tot'] for v in old.DATA['mcpdft']
                          if v['system'] == system and v['functional'] == name]
            else:
                values = next(v['states'] for v in old.DATA['on_top']
                              if v['system'] == system and v['functional'] == name
                              and v['mu'] is None)
            for i, e in enumerate(values):
                base = ct.energy(mc, name, i, g, hybrid='spinfree')['e_tot'] - e
                x, c, pw = coefficient_shift(mc, g, i)
                x *= .75 if name == 'ctPBE0' else 1.
                print(system, name, i, 'dE, +mu, +beta, +PW92',
                      base, base+x, base+x+c, base+x+c+pw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--run', type=Path, metavar='NEW_DIR')
    task.add_argument('--collect', type=Path, metavar='DIR')
    task.add_argument('--constants', action='store_true')
    task.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    args = parser.parse_args()
    if args.run:
        args.run.mkdir()
        for label in SCANS:
            run(args.run, label)
    elif args.collect:
        collect(args.collect)
    elif args.constants:
        coefficients(args.level)
    else:
        print('scan root dCAS dE slope dG(2h) dG(h) dG(Richardson), h=.01 except n2-half (.005)')
        for label, i, *values in compare(args.level, 'gpu' if args.gpu else 'cpu'):
            print(label, i, *(f'{x: .10e}' for x in values))
