"""Independent fpFW magnetic-operator audit (Sandhoefer et al., JCP 2013).

python -m benchmarks.magnetic_pc_sandhoefer
python -m benchmarks.magnetic_pc_sandhoefer --inputs DIR
# Run orca calc.inp > calc.out in each generated directory.
python -m benchmarks.magnetic_pc_sandhoefer --collect DIR

All tensor values are divided by the nuclear prefactor (bohr**-3).
The alternate orders and the literal B11 reading are diagnostics only.
See docs/M6_MAGNETIC_PC_SANDHOEFER.md for conventions and scope.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from scipy import linalg

from benchmarks import magnetic_pc as ref
from electrolites import magnetic_pc
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic

ARCHIVE = Path(__file__).parent / 'data/magnetic_pc_sandhoefer_orca7.json'
# Noncoplanar one-electron diagnostic. Every site is inequivalent. The mixed
# angular momenta and off-centre functions remove the radial p-shell symmetry.
GEOMETRY = [('He', (0., 0., 0.)), ('H', (.41, 1.12, -.48)),
            ('H', (-.75, .34, .92)), ('H', (.88, -.53, .24))]
BASIS = {'He': [[0, [13., 1.]], [0, [2.1, 1.]], [0, [.57, 1.]],
                [1, [3.8, 1.]], [1, [.69, 1.]], [2, [1.14, 1.]]],
         'H': [[0, [1.37, 1.]], [0, [.38, 1.]], [1, [.81, 1.]]]}
CASES = ('nr0', 'dkh11', 'dkh21', 'dkh22', 'dkh22_gauss', 'x2c1', 'x2c2')
ROTATIONS = {'base': np.eye(3), 'cycle': np.eye(3)[[1, 2, 0]],
             'tilt': np.array([[-10, 2, 11], [10, -5, 10], [5, 14, 2]]) / 15.}
ROTATED_CASES = ('nr0', 'dkh11', 'dkh22', 'x2c2')


def _model(frame):
    if frame == 'heh3':
        return GEOMETRY, BASIS, 4
    # Scale all charges by three, lengths by 1/3 and exponents by nine.
    # Keep input precision independent of the BLAS used for the rotation.
    symbols = {'He': 'C', 'H': 'Li'}
    xyz = [(symbols[s], np.round(ROTATIONS[frame] @ pos / 3, 14).tolist())
           for s, pos in GEOMETRY]
    basis = {symbols[s]: [[ell, [round(9 * alpha, 10), coeff]] for ell, (alpha, coeff) in shells]
             for s, shells in BASIS.items()}
    return xyz, basis, 14


def diagnostic_input(case, frame, *, displacement=None):
    """One electron, no fitted SCF density and a measured full Cartesian tensor."""
    method, order, finite = ref._options(case)
    xyz, basis, charge = _model(frame)
    if displacement is not None:
        xyz = [(s, np.round(r + d, 14).tolist())
               for (s, r), d in zip(xyz, displacement, strict=True)]
    key = method.upper() if method != 'nr' else ''
    lines = [f'! UHF {key} NoRI NoCOSX VeryTightSCF Bohrs NoAutoStart HCore']
    if key:
        lines += ['%rel', f' PictureChange {order}', f' FiniteNuc {str(finite).lower()}',
                  ' OneCenter false', 'end']
    lines += ['%basis']
    for sym, shells in basis.items():
        lines += [f' NewGTO {sym}']
        for ell, (exponent, coeff) in shells:
            lines += [f'  {"SPD"[ell]} 1', f'   1 {exponent} {coeff}']
        lines += [' end']
    lines += ['end', f'* xyz {charge} 2', *[' '.join(map(str, (s, *r))) for s, r in xyz],
              '*', '%eprnmr', f' Nuclei = all {xyz[0][0]} {{aiso, adip, PPP=1000000}}', 'end', '']
    return '\n'.join(lines)


def parse(path, case, frame, *, displacement=None):
    """Validate the echoed calculation, including its positive total energy."""
    text = path.read_text()
    inputs = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    expected = diagnostic_input(case, frame, displacement=displacement).splitlines()
    xyz, _, _ = _model(frame)
    site = xyz[0][0]
    energies = re.findall(r'FINAL SINGLE POINT ENERGY\s+([+-]?[0-9]+\.[0-9]+)', text)
    if (inputs[:len(expected)] != expected or len(energies) != 1
            or 'Program Version 7.0.0 ' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or not re.search(rf'Nucleus\s+0{site}\s*: A .*P=1000000\.0000 MHz\.au\*\*3', text)
            or text.count(' Total HFC matrix') != 1):
        raise ValueError(f'incomplete or mismatched ORCA output in {path}')
    lines = text.split(' Total HFC matrix')[1].splitlines()[2:5]
    raw = np.array([line.split() for line in lines], dtype=float) / 1.e6
    if (raw.shape != (3, 3) or not np.all(np.isfinite(raw))
            or not np.allclose(raw, raw.T, atol=1.e-10, rtol=0)):
        raise ValueError(f'expected one symmetric tensor in {path}')
    return [float(energies[0]), *raw[np.triu_indices(3)].round(10)]


def reference(root, collect):
    values = {}
    for frame in ('heh3', *ROTATIONS):
        values[frame] = {}
        for case in CASES if frame == 'heh3' else ROTATED_CASES:
            path = root / f'{frame}_{case}' / 'calc.inp'
            if collect:
                if path.read_text() != diagnostic_input(case, frame):
                    raise ValueError(f'input mismatch for {case}')
                values[frame][case] = parse(path.with_suffix('.out'), case, frame)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(diagnostic_input(case, frame))
    if collect:
        record = {'program': 'ORCA 7.0.0 UHF, P=1000000 MHz bohr^3, 2S=1',
                  'columns': 'energy (Eh), xx, xy, xz, yy, yz, zz (bohr^-3) at He or C',
                  'frames': values}
        ARCHIVE.write_text(json.dumps(record, indent=2) + '\n')


def _t(x):
    return x.swapaxes(-1, -2)


def _sym(x):
    return .5 * (x + _t(x))


def _pauli(mol, atom):
    """Direct libcint Pauli product. No use of the solver's AO derivatives."""
    zeta = mol._env[mol._atm[atom, gto.PTR_ZETA]]
    with mol.with_rinv_origin(mol.atom_coord(atom)), mol.with_rinv_zeta(zeta):
        raw = mol.intor('int1e_sa01sp').reshape(3, 4, mol.nao, mol.nao)
    # Nuclear direction first in libcint. The fourth channel is spin-free.
    return -raw[:, :3].swapaxes(0, 1)


def _mixed(left, right, gap):
    """Sum over r with (1/(E_p+E_r) + 1/(E_q+E_r)) / 2."""
    return .5 * ((left / gap) @ _t(right) + left @ _t(right / gap))


def _fp_fw(p, v, w, m, c, order):
    """Differentiate the projected Dirac problem and compare a B11 reading.

    m carries one or more spin components, with the last two axes in the
    kinetic basis. The returned B11 result is left unsymmetrized on purpose.
    """
    e = c * np.sqrt(p**2 + c**2)
    a = np.sqrt(.5 * (1 + c**2 / e))
    b = c * a / (e + c**2)
    plus = np.vstack([np.diag(a), np.diag(p * b)])
    minus = np.vstack([-np.diag(p * b), np.diag(a)])
    perturbation = _perturbation(m, p, c)
    direct = plus.T @ perturbation @ plus

    # X is AXP with p = -i grad acting on the ket, F is FC + DIP.
    # Choose 2c so the two readings have the same nonrelativistic limit.
    x, f = -m, m + _t(m)
    field = f + 2 * x
    literal = b[:, None] * field * a - a[:, None] * (2 * x) * b
    if order == 2:
        gap = e[:, None] + e
        pot = linalg.block_diag(v, w / np.outer(p, p))
        odd_v = plus.T @ pot @ minus
        odd_a = plus.T @ perturbation @ minus
        correction = _mixed(odd_a, odd_v, gap)
        direct += correction + _t(correction)
        # B7, B9 and the two qr subscripts as printed in B11. In particular,
        # do not silently replace the second block by the first one's adjoint.
        o0 = b[:, None] * w * (a / p) - a[:, None] * v * (b * p)
        o1 = -2 * a[:, None] * x * (a / p) - b[:, None] * field * (b * p)
        o2 = 2 * (p * b)[:, None] * x * b - (a / p)[:, None] * field * a
        literal += _mixed(o1, o0, gap) + _mixed(o0, o2, gap)
    return direct, 2 * c * literal


def _perturbation(m, p, c):
    ls = 2 * c * m / p
    zero = np.zeros_like(ls)
    return np.block([[zero, ls], [_t(ls), zero]])


def _x2c(p, v, w, m, c, order):
    """Negative control via the polar factor of the positive large block."""
    n = len(p)
    off = np.diag(c * p)
    d = np.block([[v, off], [off, w / np.outer(p, p) - 2 * c**2 * np.eye(n)]])
    energy, coeff = linalg.eigh(d)
    neg, pos = coeff[:, :n], coeff[:, n:]
    u, r = linalg.polar(pos[:n], side='left')
    delta = _perturbation(m, p, c)
    projected = (pos @ u.T).T @ delta @ (pos @ u.T)
    if order == 2:
        # Parallel transport the positive space and differentiate the polar
        # factor through R Omega + Omega R = dL U^T - U dL^T.
        mix = (neg.T @ delta @ pos) / (energy[n:] - energy[:n, None])
        dl = neg[:n] @ mix @ u.T
        s, q = linalg.eigh(r)
        omega = q @ ((q.T @ (dl - _t(dl)) @ q) / (s[:, None] + s)) @ q.T
        h = (u * energy[n:]) @ u.T
        projected += omega @ h - h @ omega
    return projected


def operators(helper, order, atom=0):
    """Return direct, AO-reversed and literal spin operators, in that order.

    Reversing *all* components lets the trace serve as a falsification test.
    The paper comparison is only defined for DKH and a point dipole here.
    """
    if helper.one_centre or helper.external is not None:
        raise ValueError('audit requires a full molecular nuclear potential')
    method, c = helper.method, helper.light_speed
    if not 0 <= order <= {'nr': 0, 'dkh1': 1, 'dkh2': 2, 'x2c': 2}[method]:
        raise ValueError('invalid picture-change order')
    mol, contraction = helper.get_xmol()
    m = _pauli(mol, atom)
    if not order:
        bare = contraction.T @ (m + _t(m)) @ contraction
        return bare, bare, None
    s = mol.intor_symmetric('int1e_ovlp')
    p2, u = linalg.eigh(2 * mol.intor_symmetric('int1e_kin'), s)
    p = np.sqrt(p2)
    back = u.T @ s @ contraction
    v = u.T @ mol.intor_symmetric('int1e_nuc') @ u
    w = u.T @ mol.intor_symmetric('int1e_pnucp') @ u
    paired = u.T @ np.stack([m, _t(m)]) @ u
    if method == 'x2c':
        result = _x2c(p, v, w, paired, c, order)
        literal = None
    else:
        result, raw = _fp_fw(p, v, w, paired, c, order)
        zeta = mol._env[mol._atm[atom, gto.PTR_ZETA]]
        literal = None if zeta else back.T @ raw[0] @ back
    direct, reversed_ao = back.T @ result @ back
    return direct, reversed_ao, literal


def one_electron(case, frame='heh3'):
    method, order, finite = ref._options(case)
    xyz, basis, charge = _model(frame)
    mol = gto.M(atom=xyz, basis=basis, unit='Bohr', charge=charge, spin=1, verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    helper = ScalarHelper(mol, method, light_speed=ref.C_ORCA)
    e, u = linalg.eigh(helper.get_hcore(), mol.intor_symmetric('int1e_ovlp'))
    return helper, order, np.outer(u[:, 0], u[:, 0]), e[0] + mol.energy_nuc()


def molecular(label, case):
    method, order, finite = ref._options(case)
    xyz = [(symbol, coords) for symbol, *coords in ref.SYSTEMS[label]]
    mol = gto.M(atom=xyz, basis=ref._basis(label), unit='Bohr', spin=1, verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    mf = scalar_relativistic(scf.UHF(mol), method, light_speed=ref.C_ORCA)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{label} {case} failed to converge')
    da, db = mf.make_rdm1()
    return mf.with_x2c, order, da - db, mf.e_tot


def components(tensor):
    iso = np.trace(tensor) / 3
    return iso, _sym(tensor) - np.eye(3) * iso


def tensors(helper, order, dm):
    direct, reversed_ao, literal = operators(helper, order)
    production, _ = magnetic_pc.magnetic_operators(helper, 0, picture_change=order)

    def contract(block):
        return np.einsum('abij,ji->ab', block, dm)

    np.testing.assert_allclose(contract(direct), contract(production), atol=2.e-8, rtol=2.e-9)
    return contract(direct), contract(reversed_ao), None if literal is None else contract(literal)


def unpack(row):
    upper = np.zeros((3, 3))
    upper[np.triu_indices(3)] = row[1:]
    return upper + np.triu(upper, 1).T


def mirrored(direct, alt, method):
    """Test a component-selection hypothesis inferred on the HeH3 control.

    This is deliberately not a tensor transformation. Use only for comparing
    the printed matrices, including on the held-out CLi3 geometries.
    """
    if method == 'nr':
        return _sym(direct)
    if method == 'x2c':
        selected = direct.copy()
    else:
        selected = alt + np.eye(3) * (np.trace(direct - alt) / 3)
        selected[1, 0] = selected[0, 1]
    return np.tril(selected) + np.tril(selected, -1).T


def rotation_errors(frames, case):
    """Return rotation errors for ORCA alone, then Electrolites and the mirror fit."""
    reference = unpack(frames['base'][case])
    method, *_ = ref._options(case)
    rows = []
    for frame, rot in ROTATIONS.items():
        helper, order, dm, energy = one_electron(case, frame)
        target = unpack(frames[frame][case])
        np.testing.assert_allclose(energy, frames[frame][case][0], atol=1.e-9, rtol=0)
        direct, alt, _ = operators(helper, order)
        direct, alt = np.einsum('kabij,ji->kab', np.stack([direct, alt]), dm)
        spin, _ = magnetic_pc.magnetic_operators(helper, 0, picture_change=order)
        production = np.einsum('abij,ji->ab', spin, dm)
        np.testing.assert_allclose(direct, production, atol=2.e-9, rtol=0)
        if frame == 'base':
            base = production
        rows.append([np.max(abs(target - rot @ reference @ rot.T)),
                     np.max(abs(production - rot @ base @ rot.T)),
                     np.max(abs(mirrored(direct, alt, method) - target))])
    return np.array(rows)


def compare():
    frames = json.loads(ARCHIVE.read_text())['frames']
    molecules = json.loads(ref.DATA.read_text())['examples']
    print('Signed energy and iso errors, maximum absolute SD errors. T exchanges AO indices.')
    print(f'{"case":21s} {"dE":>11s} {"dIso":>11s} {"dIso(T)":>11s} '
          f'{"dSD":>11s} {"dSD(T)":>11s} {"dSD(B11)":>11s}')

    def report(name, calc, row):
        helper, order, dm, energy = calc
        direct, alt, literal = tensors(helper, order, dm)
        target = unpack(row)
        iso, sd = components(direct - target)
        iso_t, sd_t = components(alt - target)
        last = '-' if literal is None else f'{np.max(abs(components(literal - target)[1])):.4e}'
        print(f'{name:21s} {energy-row[0]:11.4e} {iso:11.4e} {iso_t:11.4e} '
              f'{np.max(abs(sd)):11.4e} {np.max(abs(sd_t)):11.4e} {last:>11s}')

    for case, row in frames['heh3'].items():
        report('heh3_' + case, one_electron(case), row)
    for name, row in molecules.items():
        label, case = name.split('_', 1)
        if case in CASES and label in ('nh2', 'ph2'):
            report(name, molecular(label, case), row)
    print('CLi3 rotation test. ORCA against itself, solver against itself, mirror vs ORCA.')
    for case in ROTATED_CASES:
        for frame, row in zip(ROTATIONS, rotation_errors(frames, case)):
            print(f'{case:8s} {frame:8s}', *(f'{err:11.4e}' for err in row))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--inputs', type=Path)
    flags.add_argument('--collect', type=Path)
    args = parser.parse_args()
    if args.inputs or args.collect:
        reference(args.inputs or args.collect, bool(args.collect))
    else:
        compare()
