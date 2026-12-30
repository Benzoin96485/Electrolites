"""Distinguish second-order NOC conventions using ORCA 7.0.0 controls.

See docs/M6_DKH_NOC_AUDIT.md. Only the benchmark tests the alternative
electric odd block. The production model retains the derivative of A5.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks import dkh_hfc_orca as ref
from benchmarks.magnetic_pc import C_ORCA
from electrolites import dkh_hfc

ARCHIVE = Path(__file__).with_name('data')/'dkh_noc_audit_orca7.json'
PPP = 10000.
SHELLS = {'p1': (6.,), 'p2': (12., 3.), 'p3': (42., 6., 1.5),
          'p5': (80., 14., 6., 2., .9), 'tight2': (25., 9.), 'diffuse2': (8., 1.2)}
CASES = {**{name: (shells, C_ORCA) for name, shells in SHELLS.items()},
         **{f'{name}_{c}': (SHELLS[name], c)
            for name in ('p1', 'p3') for c in (137.03599976, 70., 18.)}}


def soc_scale(c):
    """Empirical ORCA SOC0 multiplier, applied to neither NOC nor the mixed term."""
    return (c*0.00729735253327)**2


def _noc_candidates(model, atom, magnetization):
    """Return AO operators with only the NOC second-order term varied."""
    fw = model.project
    field, _, _ = model._field(atom, magnetization, None)
    m = model.b.T @ model._noc(field) @ model.b
    back, xp = model.back, model.xp

    def adj(a):
        return a.conj().swapaxes(-1, -2)

    h = fw.a[:, None]*m*(2*fw.c*fw.b)
    first = h+adj(h)
    if model.order == 1:
        return {'upper': back.T @ first @ back}
    if bool(xp.any(fw.p[1:] < fw.p[:-1])):
        raise ValueError('expected increasing kinetic eigenvalues')
    # B7 in the momentum basis. The last p is the column momentum.
    n = (fw.a[:, None]*m*(fw.a/fw.p) - fw.b[:, None]*m*(fw.b*fw.p))*(2*fw.c)
    e = fw.ov
    upper = xp.triu(e)+xp.triu(e, 1).T
    lower = xp.tril(e)+xp.tril(e, -1).T

    def corrected(v):
        z = .5*((n/fw.gap) @ v.T + n @ (v/fw.gap).T)
        return back.T @ (first+z+adj(z)) @ back

    return dict(parent=corrected(e), reversed=corrected(-e),
                upper=corrected(-upper), lower=corrected(-lower))


def mirror_noc(model, atom, magnetization='charge'):
    """Candidate ORCA NOC in the AO basis, imaginary Hermitian, in bohr^-3.

    Pass a dkh_hfc._Model. Neither the property prefactor nor the mixed
    term is included. PC1 returns the unmodified first-order operator.
    """
    return _noc_candidates(model, atom, magnetization)['upper']


def inputs():
    for name, (shells, c) in CASES.items():
        for order in (1, 2):
            text = ref.pdeck(shells[0], order, 2.2)
            radial = '\n  P 1\n   '.join(f'1 {zeta} 1.0' for zeta in shells)
            text = text.replace(f'1 {shells[0]} 1.0', radial)
            if c != C_ORCA:
                text = text.replace('%rel\n', f'%rel\n C {c}\n')
            yield f'{name}/pc{order}_soc', text
            yield f'{name}/pc{order}_noc', text.replace(
                '%eprnmr\n', '%eprnmr\n AvoidSOC0Resp true\n')


def _reference(shells, c, r=2.2):
    basis = {'F': [[1, [z, 1.]] for z in shells], 'H': [[0, [200., 1.]]]}
    mol = gto.M(atom=f'F 0 0 0; H 0 0 {r}', charge=9, spin=1,
                basis=basis, unit='Bohr', verbose=0)
    return ref.scalar_relativistic(scf.UHF(mol), 'dkh2', light_speed=c).run()


def _indices(count):
    # In PySCF order, the transverse y space and the entire sigma space.
    y = 1+3*np.arange(count)
    return y, np.r_[y+1, 3*count]


def _density_block(d, count):
    """Check axial symmetry and save the independent x-response block."""
    y, z = _indices(count)
    block = d[0][np.ix_(y, z)]
    expected = np.zeros_like(d)
    expected[0][np.ix_(y, z)] = block
    expected[1][np.ix_(y-1, z)] = -block
    expected -= expected.swapaxes(1, 2)
    scale = np.max(abs(block))
    if not np.isfinite(d).all() or scale == 0 or np.max(abs(expected-d)) > 1.e-9*scale:
        raise ValueError('expected an axial antisymmetric density')
    return block.tolist()


def collect(path, text, shells, c):
    row = ref.parse(path, text)
    speed, = re.findall(r'Speed of light used\s+\.\.\.\s+([0-9.]+)',
                        (path/'calc.out').read_text())
    mf = _reference(shells, c)
    if abs(float(speed)-c) > 1.e-10 or abs(row['energy']-mf.e_tot) > 1.e-10:
        raise ValueError(f'wrong reference in {path}')
    key = 'pnucorb0_spin' if 'AvoidSOC0Resp true' in text else 'psoc0_el'
    d = ref.read_density(path, mf, key)[2]
    raw = np.array(row['raw'])
    if (np.max(abs(raw-np.diag([raw[0, 0], raw[0, 0], 0.]))) > 1.e-8*abs(raw[0, 0])
            or abs(row['DIA'][1]-row['DIA'][2]) > 1.01e-4 or abs(row['DIA'][0]) > 5.1e-5):
        raise ValueError(f'expected an axial hyperfine tensor in {path}')
    return dict(energy=row['energy'], residual=row['residual'], xx=row['raw'][0][0],
                dia=row['DIA'][1], response=_density_block(d, len(shells)))


def archive(root=None):
    decks = dict(inputs())
    digest = hashlib.sha256(json.dumps(decks, sort_keys=True).encode()).hexdigest()
    if root is not None:
        return dict(version='ORCA 7.0.0', inputs=digest,
                    units='Eh, MHz at PPP=10000, negative of exported density in PySCF order',
                    records={k: collect(root/k, text, *CASES[k.split('/')[0]])
                             for k, text in decks.items()})
    data = json.loads(ARCHIVE.read_text())
    if (data['version'] != 'ORCA 7.0.0' or data['inputs'] != digest
            or set(data['records']) != set(decks)):
        raise ValueError('archive does not match ORCA 7.0.0 deck set')
    return data


def _rel(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def radial(data, name):
    """Recover projected sources directly from the one-electron response."""
    shells, c = CASES[name]
    mf = _reference(shells, c)
    y, z = _indices(len(shells))
    occ = mf.mo_coeff[0, :, 0]
    # Fix the arbitrary orbital phase for reporting individual components.
    occ = occ*np.sign(occ[np.argmax(abs(occ))])
    overlap = mf.get_ovlp()
    energy = mf.mo_energy[0, 0]
    gap = (mf.get_hcore()-energy*overlap)[np.ix_(y, y)]
    if (max(abs(occ[y])) > 1.e-8 or max(abs(occ[y-1])) > 1.e-8
            or np.linalg.eigvalsh(gap).min() <= 0):
        raise ValueError('expected an isolated sigma ground state')
    model = dkh_hfc._Model(mf.with_x2c)
    first = dkh_hfc.operators(mf.with_x2c, 0, picture_change=1)
    second = model.terms(0, 'charge')
    candidates = _noc_candidates(model, 0, 'charge')
    np.testing.assert_allclose(candidates['parent'], second['noc'], rtol=0., atol=1.e-11)

    def block(op):
        return op[0].imag[np.ix_(y, z)]

    def projected(op):
        return block(op) @ occ[z]

    def source(d):
        # For one occupied orbital, d S o gives the response amplitude.
        # The one-electron Hessian in this subspace is just H - energy S.
        return -gap @ d @ (overlap @ occ)[z]

    rows = [data[f'{name}/pc{i}_{route}'] for i in (1, 2) for route in ('soc', 'noc')]
    s1, n1, s2, n2 = [np.array(row['response']) for row in rows]
    delta = source(n2-n1)
    predictions = {k: projected(v-first['noc']) for k, v in candidates.items()}
    errors = {k: _rel(v, delta) for k, v in predictions.items()}
    parent = predictions['parent']
    # The component orthogonal to the A5 prediction rules out any rescaling.
    perpendicular = _rel(parent*(parent @ delta)/(parent @ parent), delta)
    # The reverse route supplies an independent SOC0 normalization. Both
    # off-diagonal blocks contribute, with identical signs.
    half = .5*float(occ @ second['mixed'][0, 0] @ occ)
    forward, reverse, inferred = [], [], []
    for i, (soc, noc, s, n, direct) in enumerate((
            (first['soc'], first['noc'], s1, n1, 0.),
            (second['soc'], candidates['upper'], s2, n2, half))):
        forward.append(abs(2*np.vdot(s, block(noc))+direct-rows[2*i]['xx']/PPP))
        orbital = 2*np.vdot(n, block(soc))
        target = rows[2*i+1]['xx']/PPP-direct
        reverse.append(abs(soc_scale(c)*orbital-target))
        inferred.append(float(np.sqrt(target/orbital)/c))
    return dict(name=name, c=c, shells=len(shells),
                energy=max(abs(row['energy']-mf.e_tot) for row in rows),
                residual=max(row['residual'] for row in rows),
                pc1_noc=_rel(source(n1), projected(first['noc'])),
                pc1_soc=_rel(source(s1), soc_scale(c)*projected(first['soc'])),
                delta_soc=_rel(source(s2-s1), soc_scale(c)*projected(second['soc']-first['soc'])),
                delta_noc=errors, observed=delta.tolist(), parent=parent.tolist(),
                perpendicular=perpendicular, alpha=inferred,
                forward=float(max(forward)), reverse=float(max(reverse)),
                dia_mhz=max(abs(row['dia']-half*PPP) for row in rows[2:]))


def rkb_control():
    """Independent signed derivative with an explicit negative-energy sum.

    Choose tight2 so the numerical L/r^3 integration at F sees negligible
    overlap with the very narrow s Gaussian centred at the distant H.
    """
    from benchmarks import dkh_hfc as rkb

    mf = _reference(*CASES['tight2'])
    h, _ = rkb.effective(mf, 0.)
    zero = np.zeros(3)
    j = np.array([.5*(h(zero, a, 2)-h(zero, -a, 2)) for a in np.eye(3)])
    ops = _noc_candidates(dkh_hfc._Model(mf.with_x2c), 0, 'charge')
    return {key: float(abs(v-j).max()) for key, v in ops.items()}


def single_shell(data, group, zeta, r):
    """Revisit the archived PC2/PC1 density ratios, including the H function."""
    rows = [data['nucorb/'+ref.key(group, zeta, i).split('/')[1]] for i in (1, 2)]
    if any('failed' in row for row in rows):
        return None
    target = rows[1]['x_response_zy']/rows[0]['x_response_zy']
    mf = _reference((zeta,), C_ORCA, r)
    ops = _noc_candidates(dkh_hfc._Model(mf.with_x2c), 0, 'charge')
    first = dkh_hfc.operators(mf.with_x2c, 0, picture_change=1)['noc']
    occ = mf.mo_coeff[0, :, 0]

    def project(op):
        return op[0, 1].imag @ occ

    return {key: float(abs(project(v)/project(first)-target)) for key, v in ops.items()}


def molecular(data, group, system, case, root=None):
    """Compare full 3 by 3 tensors with the archived molecular controls.

    The default prediction solves for a fresh SOC response. Passing the
    original ORCA directory additionally tests fixed-density contractions.
    """
    name = f'{group}/{system}_{case}'
    reverse = f'nucorb/{system}_{case}'
    if root is not None:
        decks = dict(ref.inputs())
        # Use the property file from the same SCF as the exported density.
        data = {k: ref.parse(root/k, decks[k]) for k in (name, reverse)}
    raw = np.array(data[name]['raw'])/1.e6
    mf = ref.reference(system, case)
    model = dkh_hfc._Model(mf.with_x2c)
    ops = model.terms(0, 'charge')
    candidates = _noc_candidates(model, 0, 'charge')
    np.testing.assert_allclose(ops['noc'], candidates['parent'], atol=1.e-9, rtol=0.)
    scale = soc_scale(C_ORCA)

    def half(spin):
        return .5*np.einsum('abij,ij->ab', ops['mixed'], spin)

    def errors(d, spin):
        target = raw-half(spin)
        return {k: float(abs(target-np.einsum('aij,bij->ab', d, v.imag)).max())
                for k, v in candidates.items()}

    soc = ref.response_density(mf, ops['soc'])
    alpha, beta = mf.make_rdm1()
    result = dict(name=name, fresh=errors(soc*scale, alpha-beta))
    if root is not None:
        _, spin, d = ref.read_density(root/name, mf, 'psoc0_el')
        _, t, dn = ref.read_density(root/reverse, mf, 'pnucorb0_spin')
        result['fixed'] = errors(d, spin)
        target = np.array(data[reverse]['raw'])/1.e6-half(t)
        orbital = np.einsum('bij,aij->ab', dn, ops['soc'].imag)
        result['reverse'] = float(abs(target-scale*orbital).max())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--inputs', type=Path)
    actions.add_argument('--collect', type=Path)
    actions.add_argument('--densities', type=Path, help='directory from dkh_hfc_orca')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for key, text in inputs():
            folder = args.inputs/key
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(text)
            (folder/'calc.json.conf').write_text(json.dumps(ref.CONFIG))
        return
    if args.collect:
        text = json.dumps(archive(args.collect), allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(text+'\n')
        else:
            print(text)
        return

    def report(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    data = archive()['records']
    for name in CASES:
        report(radial(data, name))
    report(dict(name='RKB', errors=rkb_control()))
    prior = ref.archive()['records']
    for group, cases in ref.MODELS.items():
        for zeta, r in cases:
            row = single_shell(prior, group, zeta, r)
            if row is not None:
                report(dict(name='single', zeta=zeta, r=r, errors=row))
    for group in ('tight', 'more'):
        for system in ref.SYSTEMS[group]:
            for case in ref.ORDERS[group]:
                if case.startswith('dkh22'):
                    report(molecular(prior, group, system, case, args.densities))


if __name__ == '__main__':
    main()
