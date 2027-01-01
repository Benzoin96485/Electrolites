"""Independent controls of a local four-component orbital diamagnetic term."""
import argparse
import json

import numpy as np
from pyscf import gto, scf, dft
from pyscf.data import nist
from scipy.special import erf

from electrolites import spinor_ssc as ssc
from electrolites._population import host
from .spinor_ssc import _molecule, _state


def grid(state, pairs, *, level=4, magnetization='point', chunk=8192):
    """Real-space integral via the two Pauli spinors and explicit cross products."""
    from electrolites.magnetic_pc import _zeta
    mol = state.mol
    grid = dft.gen_grid.Grids(mol)
    grid.radii_adjust = None
    grid.prune = None
    grid.level = level
    grid.build()
    co = host(state.mo_coeff)[:, host(state.mo_occ) > 0]
    la = (host(state.large) @ co).reshape(2, mol.nao, -1)
    sm = (host(state.small) @ co).reshape(2, mol.nao, -1)
    output = np.zeros((2, len(pairs), 3, 3))

    def potential(coords, i):
        r = coords-mol.atom_coord(i)
        dist = np.linalg.norm(r, axis=1)
        z = _zeta(mol, i, magnetization)
        x = np.sqrt(z)*dist
        f = (erf(x)-2*x*np.exp(-x*x)/np.sqrt(np.pi)) if z else 1.
        field = r*(f/dist**3)[:, None]
        return np.cross(np.eye(3), field[:, None, :])

    for start in range(0, len(grid.coords), chunk):
        s = slice(start, start+chunk)
        coords = grid.coords[s]
        ao = dft.numint.eval_ao(mol, coords, deriv=1)
        a, b = ao[0] @ la
        dx, dy, dz = ao[1:] @ sm[0]
        ex, ey, ez = ao[1:] @ sm[1]
        # sigma.grad on an occupied spinor, ignoring the common phase -i.
        c, d = dz+ex-1j*ey, dx+1j*dy-ez
        rho = np.stack([(abs(u)**2+abs(v)**2).sum(axis=1) for u, v in ((a, b), (c, d))])
        field = {t: potential(coords, t) for t in {i for pair in pairs for i in pair}}
        for k, (i, j) in enumerate(pairs):
            prod = field[i] @ field[j].swapaxes(-1, -2)
            output[:, k] += np.einsum('sg,gab->sab', rho*grid.weights[s], prod)
    return output


def check(label, *, speed=12., level=4, gpu=False, exponent='point'):
    state = _state(label, gpu, speed)
    d = ssc.diamagnetic(state, magnetization=exponent)
    g = grid(state, d.pairs, level=level, magnetization=exponent)
    f = np.stack([host(d.large), host(d.small)])*speed**4
    return dict(label=label, exponent=exponent, speed=speed, level=level,
                maxima=np.max(abs(f), axis=(1, 2, 3)).tolist(),
                errors=np.max(abs(g-f), axis=(1, 2, 3)).tolist(), gpu=gpu)


def limit(label, *, gpu=False, c=60.):
    """Compare the full tensor with nonrelativistic Ramsey components."""
    from electrolites import nmr
    mol = _molecule(label)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=5.e-10)
    if not mf.converged:
        raise ArithmeticError('RHF reference did not converge')
    ref = nmr.spin_spin(mf, tol=1.e-12, max_cycle=180)
    errors = []
    for speed in (c, 2*c, 4*c, 8*c):
        s = _state(label, gpu, speed)
        # nmr.spin_spin orders pairs from higher to lower index.
        a = ssc.sternheim(s, ref['pairs'], magnetization='point')
        if tuple(ref['pairs']) != a.pairs:
            raise ArithmeticError('nuclear pair ordering differs')
        scale = (nist.ALPHA*speed)**4
        errors.append([float(np.max(abs(host(t)*scale-ref['J'][key])))
                       for t, key in ((a.J, 'total'), (a.J_diamagnetic, 'dso'))])
    return dict(label=label, gpu=gpu, c=c, errors=errors,
                rhf=ref['J_iso']['total'].tolist(), dso=ref['J_iso']['dso'].tolist())


def hydride(metal, *, tight=3):
    """Table I and Sec. III of Enevoldsen et al., JCP 112, 3493 (2000)."""
    specs = {
        'H': (3.062819, (10, 3), (.10304, .31560)),
        'C': (2.230517, (19, 10, 4), (.06924,)*3),
        'Si': (2.054070, (23, 13, 5), (.08216,)*3),
    }
    basis = {}
    for atom in (metal, 'H'):
        beta, counts, starts = specs[atom]
        shells = []
        for l, (count, alpha) in enumerate(zip(counts, starts, strict=True)):
            powers = np.arange(count)
            if l == 0:
                # Table I footnotes a,b. k starts at zero. Three extra tight s.
                powers[-3:] += (1 if atom == 'H' else 2)*np.arange(1, 4)
                powers = powers[:count-3+tight]
            if l == 2:
                powers *= 2  # Table I footnote c
            for k in powers:
                shells.append([l, [alpha*beta**k, 1.]])
        basis[atom] = shells
    r = {'C': 1.09, 'Si': 1.48}[metal]
    h = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])*r/np.sqrt(3.)
    atoms = [(metal, np.zeros(3))]+[('H', v) for v in h]
    return gto.M(atom=atoms, basis=basis, verbose=0)


def native_input(metal, *, tight=3, grid=None):
    """Uncontracted ORCA input for the nonrelativistic DSO-only check."""
    mol = hydride(metal, tight=tight)
    lines = ['! RHF NoAutoStart VeryTightSCF NoSym Bohrs NoRI', '%maxcore 3000', '%basis']
    if grid is not None:
        lines.insert(-1, f'%method AngularGrid {grid} IntAcc 12 end')
    for key, basis in mol._basis.items():
        lines.append(f' NewGTO {key}')
        for l, (a, coeff) in basis:
            lines.extend([f'  {"SPD"[l]} 1', f'   1 {a:.15g} {coeff}'])
        lines.append(' end')
    lines.extend(['end', '* xyz 0 1'])
    for i, (x, y, z) in enumerate(mol.atom_coords()):
        lines.append(f'{mol.atom_symbol(i)} {x:.15g} {y:.15g} {z:.15g}')
    lines.extend(['*', '%eprnmr', ' Tol 1e-10', ' PrintReducedCoupling true',
                  f' Nuclei = all {metal} {{ ssdso }}', ' Nuclei = all H { ssdso }', 'end'])
    return '\n'.join(lines)+'\n'


def native_cases():
    for metal in ('C', 'Si'):
        for count in (0, 3):
            for grid in ((None, 7) if count == 0 else (None, 4, 7)):
                key = f'hydride{metal}{count}'+('' if grid is None else f'g{grid}')
                yield key, metal, count, grid, native_input(metal, tight=count, grid=grid)


def native_archive(root, *, prepare):
    """Write input directories or read completed jobs and validate all pairs."""
    import re
    from itertools import combinations
    from pathlib import Path
    rows = {}
    for name, metal, tight, grid, text in native_cases():
        folder = Path(root)/name
        if prepare:
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'m.inp').write_text(text)
            continue
        if (folder/'m.inp').read_text() != text:
            raise ValueError('input changed in '+name)
        log = (folder/'m.out').read_text()
        prop = (folder/'m.property.txt').read_text()
        if 'ORCA TERMINATED NORMALLY' not in log or 'Performing DSO num. integration' not in log:
            raise ValueError('incomplete calculation in '+name)
        terms = dict(re.findall(r'&numOfNucPairs(\w+) .*?\] (\d+) "', prop))
        if terms != {'DSO': '10', 'PSO': '0', 'FC': '0', 'SD': '0', 'SD_FC': '0'}:
            raise ValueError('expected only DSO in '+name)
        nums = prop.split('&pairsTotalSSCIso')[1].splitlines()[3:13]
        info = prop.split('&pairsInfo')[1].splitlines()[3:13]
        pairs = {}
        for a, b in zip(info, nums, strict=True):
            index, i, z, j, q = map(int, a.split())
            k, v = b.split()
            expected = 1 if i else {'C': 6, 'Si': 14}[metal]
            if index != int(k) or z != expected or q != 1:
                raise ValueError('unexpected nuclear pair in '+name)
            pairs[i, j] = float(v)
        if set(pairs) != set(combinations(range(5), 2)):
            raise ValueError('incomplete pairs in '+name)
        rows[name] = dict(metal=metal, tight=tight, grid=grid,
                          version=re.search(r'Program Version\s+(\S+)', log)[1],
                          energy=float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[1]),
                          points=int(re.search(r'Total number of grid points\s+\.\.\.\s+(\d+)', log)[1]),
                          J=[pairs[key] for key in sorted(pairs)])
    return rows


def table_iv(metal, *, tight=3, nquad=48):
    """Nonrelativistic J(OD) in Hz, nuclear factors as in the 2000 paper."""
    from electrolites import nmr
    mol = hydride(metal, tight=tight)
    mf = scf.RHF(mol).run(conv_tol=1.e-11, conv_tol_grad=2.e-6)
    if not mf.converged:
        raise ArithmeticError('RHF reference did not converge')
    g = [1.404824 if metal == 'C' else -1.11058]+[5.585694]*4
    r = []
    for i, j in ((0, 1), (1, 2)):
        b = nmr.dso_integral(mol, mol.atom_coord(i), mol.atom_coord(j), nquad=nquad)
        w = np.einsum('aaij,ij->', b, mf.make_rdm1())
        unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2/nist.PLANCK
        r.append(float(2*w/3*unit*nist.ALPHA**4*g[i]*g[j]))
    published = {'C': [.24, -3.50], 'Si': [-.02, -2.37]}[metal]
    return dict(metal=metal, tight=tight, nquad=nquad, energy=mf.e_tot, nao=mol.nao,
                table_iv=published, mixed_derivative=r, half=[v/2 for v in r])


def external(label, *, gpu=False):
    """Compare the independent DHF Sternheim solver, which uses LL alone."""
    from pyscf.prop.ssc import dhf, rhf
    from pyscf import lib
    s = _state(label, gpu, None)
    m = s.mol.copy()
    mf = scf.DHF(m)
    mf.conv_tol = 1.e-13
    mf.conv_tol_grad = 1.e-9
    mf.direct_scf_tol = 1.e-15
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError('DHF reference did not converge')
    sol = dhf.SpinSpinCoupling(mf)
    sol.mb, sol.conv_tol, sol.max_cycle_cphf = 'sternheim', 1.e-12, 120
    sol.nuc_pair = [(i, j) for i in range(m.natm) for j in range(m.natm) if i != j]
    x = ssc.sternheim(s, sol.nuc_pair, magnetization='point')
    co, occ, e = (a[..., m.nao_2c():] for a in (mf.mo_coeff, mf.mo_occ, mf.mo_energy))
    h = np.array(dhf.make_h1(m, co, occ, list(range(m.natm))))
    vind = dhf.gen_vind(mf, co, occ)
    f = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2/nist.PLANCK
    gg = np.array([x.isotopes[i].g_N*x.isotopes[j].g_N for i, j in x.pairs])
    unit = (f*gg)[:, None, None]
    scale = (x.magnetic.speed*nist.ALPHA)**4

    def hz(v):
        return float(np.max(abs(v*unit)))

    diag = x.diamagnetic
    out = dict(label=label, gpu=gpu, ground=s.e_tot-mf.e_tot, J=host(x.J_iso).tolist(),
               small_hz=hz(host(diag.small)))
    para = host(x.energy_derivative-diag.energy_derivative)
    for mag in (1., 100., 10000.):
        mo = sol.solve_mo1(h1=h*mag)[0]/mag
        err = mo*(e[occ == 0, None]-e[occ > 0])+h+vind(mo).reshape(h.shape)
        p = sol.make_para(m, mo, mf.mo_coeff, mf.mo_occ)
        out['cp%g' % mag] = dict(residual=float(np.max(abs(err))), error_hz=hz(p/scale-para))
    for points in (30, 48, 64):
        with lib.temporary_env(rhf, NUMINT_GRIDS=points):
            ll = sol.make_dia(m, mf.make_rdm1(), mb=sol.mb)
        out['ll%d' % points] = hz(ll/scale-host(diag.large))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label', default='HeH', choices=['HeH', 'H2', 'water', 'LiH'])
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--mode', default='grid', choices=['grid', 'limit', 'pyscf', 'hydride'])
    ap.add_argument('--level', type=int, default=6)
    io = ap.add_mutually_exclusive_group()
    io.add_argument('--prepare')
    io.add_argument('--collect')
    opts = ap.parse_args()
    if opts.prepare:
        native_archive(opts.prepare, prepare=True)
    elif opts.collect:
        print(json.dumps(native_archive(opts.collect, prepare=False), indent=2))
    elif opts.mode == 'hydride':
        for metal in ('C', 'Si'):
            for n in (0, 3):
                print(json.dumps(table_iv(metal, tight=n)))
    elif opts.mode == 'grid':
        for z in ('point', 2.3, 200.):
            print(json.dumps(check(opts.label, level=opts.level, gpu=opts.gpu, exponent=z)))
    else:
        method = limit if opts.mode == 'limit' else external
        print(json.dumps(method(opts.label, gpu=opts.gpu)))
