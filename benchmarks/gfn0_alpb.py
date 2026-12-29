"""GFN0/ALPB energy differences, gradient decomposition and isolated-ion limits.

Use --run /path/to/otool_xtb --work FRESH or --extract --work DIRECTORY.
With no mode option, replay the packaged reference and derivative controls.
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
import json
from math import pi, sqrt
import subprocess

import numpy as np
from pyscf.data.elements import charge
from scipy.special import erf

from benchmarks import gfn0 as gas
from electrolites import gfn0_data
from electrolites.gfn_data import SOLVENTS

ARCHIVE = gas.ARCHIVE.with_name('gfn0_alpb.json')
SINGULAR = 'eeq_chrgeq_gbsa: Coulomb matrix is singular, cannot solve lin. eq.'
FAILED = {'probe_Rb_water', 'rb_3.8', 'rb_4.1', 'rb_4.3'}
FD = [('water', 'water'), ('water', 'hexane'), ('ammonium', 'water'),
      ('oh', 'water'), ('cuhp', 'water'), ('bf', 'acetonitrile'),
      ('formaldehyde', 'acetonitrile'), ('probe_Yb', 'water'),
      ('h2s', 'dmso'), ('mol', 'ethanol')]
MEDIA = ('water', 'acetonitrile', 'hexane')
RADII = (120, 420, 900)


def cases():
    """Gas references include all monoatomic and separated-ion controls."""
    systems = {**gas.cases(), **gas.probes()}
    out = {name+'_water': (case, 'water', 0.) for name, case in systems.items()}
    for key in ('water', 'ammonium'):
        for s in SOLVENTS:
            out[key+'_'+s] = systems[key], s, 0.
    for key, sol in FD:
        for h in (0., -.002, -.001, .001, .002):
            label = key+'_'+sol+(f'_{h}' if h else '')
            out[label] = systems[key], sol, h
    for a in ('Cl', 'Mg', 'Na'):
        for q in range(-1, 2 if a == 'Na' else 3):
            case = (q, 1+(charge(a)-q) % 2, a+' .03 .02 -.01')
            for s in ('gas', *MEDIA):
                out[f'ion_{a}{q:+}_{s}'] = case, s, 0.
    for a, q in [('Cl', -1), ('Mg', 2)]:
        for r in RADII:
            case = (2*q, 1, f'{a} 0 0 0;{a} 0 0 {r*gas.BOHR:.15g}')
            for s in ('gas', *MEDIA):
                out[f'pair_{a}{r}_{s}'] = case, s, 0.
    for r in (3.8, 4.1, 4.3, 4.5, 4.7, 5.0, 5.3, 5.6, 6.0, 7.0):
        out[f'rb_{r}'] = (0, 1, f'Rb 0 0 0;H 0 0 {r*gas.BOHR:.15g}'), 'water', 0.
    return out


def ion(symbol, q, solvent, *, dielectric=None, parameters=None):
    """One-sphere limit at zero coordination, with all signed contributions."""
    data = gfn0_data.solvent_parameters(solvent) if parameters is None else parameters
    p = gfn0_data._parameters(gfn0_data.archive_path())[0][symbol]
    z = charge(symbol)-1
    a = data['radii'][z]/.529177210903
    eps, scale, offset = data['alpb'][:3]
    if dielectric is not None:
        eps = dielectric
    beta = .571412/eps
    k = (1/eps-1)/(1+beta)
    b = scale*(a-.1*offset/.529177210903)
    rs = a+data['cds'][0]/.529177210903
    area = 4*pi*(rs**2+(.3/.529177210903)**2/5)
    u = q*p['eeqChi']
    self_energy = .5*q*q*(p['eeqGam']+sqrt(2/pi)/p['eeqAlp'])
    hb = -data['cds'][95+z]**2*area*q*q/(4*pi*627.509474063*rs**2)
    sphere = .5*q*q*k*(1/b+beta/a)
    cavity = 1.e-5*data['cds'][1+z]*area
    return dict(linear=u, self_energy=self_energy, electrostatic=u+self_energy,
                electrostatic_solvation=sphere, hydrogen_bond=hb, cavity=cavity,
                shift=data['shift'][2]/627.509474063, radius=a, born=b, k=k, beta=beta)


def pair(symbol, q, solvent, r, *, parameters=None):
    """Symmetric distant pair. The shift occurs once per molecule."""
    p = ion(symbol, q, solvent, parameters=parameters)
    a, b, k, beta = (p[key] for key in ('radius', 'born', 'k', 'beta'))
    size = (a**2*(a**2+r**2/1.6)**2)**(1/6)
    t = 1+1.028*r/(16*b)
    f = r+b*t**-16
    df = 1-1.028*t**-17
    dlog_size = 2*r/(3*(r*r+1.6*a*a))
    vacuum = 2*p['electrostatic']+q*q/r
    polar = q*q*k*(1/b+1/f+2*beta/size)
    area = 2*(p['cavity']+p['hydrogen_bond'])+p['shift']
    g_vacuum = -q*q/(r*r)
    g_polar = -q*q*k*(df/f**2+2*beta*dlog_size/size)
    return vacuum+polar+area, g_vacuum, g_polar


def discrepancy(mf):
    """Reconstruct the external gradient discrepancy using a separate adjoint solve."""
    import torch
    m = mf._build(deriv=True)
    p = m.solvent
    q = m.q.detach()
    # Independent NumPy KKT solve for the derivative of the band energy
    # with respect to the EEQ right hand side at fixed overlap.
    widths = m.atoms('eeqAlp').cpu().numpy()
    gam = m.atoms('eeqGam').cpu().numpy()
    r = np.linalg.norm(mf.xyz[:, None]-mf.xyz, axis=-1)
    np.fill_diagonal(r, 1.)
    j = erf(r/np.hypot(widths[:, None], widths))/r
    np.fill_diagonal(j, gam+sqrt(2/pi)/widths)
    kkt = np.ones((m.n+1, m.n+1))
    kkt[:-1, :-1] = (j+p.matrix.detach().cpu().numpy()
                     +2*np.diag(p.hydrogen.detach().cpu().numpy()))
    kkt[-1, -1] = 0.
    rhs = torch.autograd.grad((mf._dm*m.h).sum(), m.q, retain_graph=True)[0]
    z = m.value(np.linalg.solve(kkt, np.r_[rhs.cpu().numpy(), 0.])[:-1])

    def grad(v):
        return torch.autograd.grad(v, m.x, retain_graph=True)[0].cpu().numpy()

    return grad(.5*q@p.matrix@q), grad(-z@p.matrix@q), grad(-(z*q)@p.hydrogen)


def hydrogen_radius(r):
    """A scalar, high-precision H Born radius for RbH in water at distance r."""
    params = gfn0_data.solvent_parameters('water')
    with localcontext() as ctx:
        ctx.prec = 75
        bohr = Decimal('.529177210903')
        d = Decimal(str(r))
        a = Decimal(str(params['radii'][0]))/bohr
        rho = Decimal(str(params['radii'][36]))*Decimal(str(params['alpb'][39]))/bohr
        scale = Decimal(str(params['alpb'][1]))
        c, b = max(a, d-rho), d+rho
        psi = a/2*(1/c-1/b+(rho*rho-d*d)*(1/c**2-1/b**2)/(4*d)-(b/c).ln()/(2*d))
        x = psi*(1-Decimal('.80')*psi+Decimal('4.85')*psi**2)
        t = ((2*x).exp()-1)/((2*x).exp()+1)
        return float(scale*a/(1-t)), float(x)


def saturation():
    """Distance where 1-tanh(x) passes half the spacing below one."""
    lo, hi = 4.3, 4.5
    for _ in range(45):
        r = .5*(lo+hi)
        if hydrogen_radius(r)[1] > .5*np.log(2.**55-1):
            lo = r
        else:
            hi = r
    return .5*(lo+hi)


def extract(folder, case, solvent, move):
    out = (folder/'run.out').read_text()
    if SINGULAR not in out:
        return gas.extract(folder, case, solvent, move)
    text, args = gas.deck(case, solvent, move)
    if (gas.VERSION not in out or (folder/'coord').read_text() != text
            or ' '+' '.join(args)+'\n' not in out or 'abnormal termination of xtb' not in out
            or (folder/'coord.engrad').exists()):
        raise ValueError(f'malformed failed experiment in {folder}')
    return dict(error=SINGULAR, sha256=gas.digest(case, solvent, move))


def load(path=ARCHIVE):
    records = json.loads(path.read_text())
    systems = cases()
    data = records['cases']
    if records['version'] != gas.VERSION or data.keys() != systems.keys():
        raise ValueError('incomplete GFN0/ALPB records or wrong version')
    for key, args in systems.items():
        if data[key]['sha256'] != gas.digest(*args):
            raise ValueError(f'inconsistent input for {key}')
    return data


def record(args):
    systems = cases()

    def one(key):
        folder = args.work/key
        if args.run:
            try:
                gas.execute(args.run.resolve(), folder, *systems[key])
            except subprocess.CalledProcessError:
                if key not in FAILED or SINGULAR not in (folder/'run.out').read_text():
                    raise
        return key, extract(folder, *systems[key])

    with ThreadPoolExecutor(args.jobs) as pool:
        gas.write(args.out, dict(pool.map(one, systems)))


def fixed_surface_step(case, solvent, h=1.e-4, *, parameters=None):
    """Keep the surface quadrature mask fixed using only the input geometry."""
    if solvent == 'gas':
        return h
    from pyscf.dft.gen_grid import MakeAngularGrid
    names, xyz, _, _ = gas.geom(case)
    dr = gas.displacement(xyz.shape)
    p = gfn0_data.solvent_parameters(solvent) if parameters is None else parameters
    z = np.array([charge(a)-1 for a in names])
    a = (p['radii'][z]+p['cds'][0])/.529177210903
    grid = MakeAngularGrid(230)[:, :3]
    diag = np.eye(len(a), dtype=bool)[:, None, :]

    def visible(step):
        x = xyz+step*dr
        rays = x[:, None, :]+grid[None, :, :]*a[:, None, None]
        d = np.linalg.norm(rays[:, :, None, :]-x, axis=-1)
        u = np.clip((d-a)*(.529177210903/.3), -1., 1.)
        fraction = np.where(diag, 1., .5+.75*u-.25*u**3).prod(axis=-1)
        return fraction > 1.e-6

    mask = visible(0.)
    for _ in range(12):
        if all(np.array_equal(visible(k*h), mask) for k in (-2, -1, 1, 2)):
            return h
        h *= .5
    raise ValueError('no constant-mask surface stencil')


def external_fd(data, label, step=.001):
    e = [data[f'{label}_{step*k}']['energy'] for k in (-2, -1, 1, 2)]
    return (e[0]-8*e[1]+8*e[2]-e[3])/(12*step)


def saturation_scan(device='cpu'):
    from electrolites.gfn0 import GFN0
    center = saturation()
    values = []
    for h in (-1.e-4, -1.e-5, -1.e-6, 0., 1.e-6, 1.e-5, 1.e-4):
        r = center+h
        mol = gas.molecule((0, 1, f'Rb 0 0 0;H 0 0 {r*gas.BOHR:.16g}'))
        mf = GFN0(mol, solvent='water', device=device).run()
        b = float(mf._model.solvent.born[1])
        ref, _ = hydrogen_radius(r)
        values.append((r, b/ref-1, mf.e_tot, mf.gradient()[1, 2]))
    return np.array(values)


def replay(path, device, fd):
    """Separate raw discrepancies from residuals of the proposed explanations."""
    from electrolites.gfn0 import GFN0
    records = load(path)
    results, isolated, separated, displacements, directions = {}, {}, {}, {}, {}
    for key, (case, solvent, h) in cases().items():
        if h:
            continue
        ref = records[key]

        def driver(mol, solvent=solvent):
            return GFN0(mol, solvent=None if solvent == 'gas' else solvent, device=device)

        mf = driver(gas.molecule(case)).run()
        g = mf.gradient()
        if fd:
            step = fixed_surface_step(case, solvent)
            directions[key] = {'h=.001': gas.direction(case, driver, g),
                               'fixed mask': gas.direction(case, driver, g, step),
                               'halvings': int(round(np.log2(1.e-4/step)))}
        if 'error' in ref:
            print('xTB error', key, ref['error'], 'native energy', mf.e_tot)
            continue
        if solvent == 'gas':
            continue
        err = gas.errors(mf, g, ref)
        if mf.basis.mol.natm == 1:
            p = ion(mf.basis.symbols[0], mf.charge, solvent)
            omission = p['electrostatic']+p['electrostatic_solvation']+p['hydrogen_bond']
            isolated[key] = dict(energy=err['energy'],
                                 after_terms=abs(mf.e_tot-ref['energy']-omission))
            continue
        terms = discrepancy(mf)
        err['after_terms'] = float(abs(g-ref['gradient']-sum(terms)).max())
        if key.startswith('pair_'):
            r = np.linalg.norm(mf.xyz[0]-mf.xyz[1])
            e, bare, polar = pair(mf.basis.symbols[0], mf.charge//2, solvent, r)
            separated[key] = dict(energy=err['energy'], gradient=err['gradient'],
                                  external_dE=abs(ref['terms']['electrostatic']-e),
                                  external_dg=abs(ref['gradient'][1][2]-bare),
                                  native_dg=abs(g[1, 2]-bare-polar))
        else:
            results[key] = err
        if f'{key}_0.001' in records:
            f = external_fd(records, key)
            displacements[key] = dict(native=abs(f-g[1, 0]),
                                      external=abs(f-ref['gradient'][1][0]))
            print('x component', key, 'native', g[1, 0], 'printed', ref['gradient'][1][0],
                  'FD5', f, 'omitted', *(v[1, 0] for v in terms))
    for label, rows in [('molecules', results), ('single atoms', isolated),
                        ('separated ions', separated), ('xTB energy differences', displacements),
                        ('independent native directions', directions)]:
        if rows:
            print(device, label, len(rows))
            gas.summarize(rows)
    if fd:
        for key, row in directions.items():
            if row['h=.001'] > 1.e-8 or row['halvings']:
                print('check displacement interval', key, row)
    print('RbH distance, radius relative error, energy, derivative')
    print(saturation_scan(device))
    return results


def main():
    args = gas.parser(__doc__, ARCHIVE)
    if args.run or args.extract:
        record(args)
    else:
        replay(args.out, args.device, args.fd)


if __name__ == '__main__':
    main()
