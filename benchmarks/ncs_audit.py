"""J02 NCS controls on fixed electronic states from public examples.

Run `python -m benchmarks.ncs_audit`. Use `--orca-input DIR` to write two
independent ORCA 7 input files. No program is launched by that option.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from electrolites import ncs, nmr
from benchmarks.ncs import DATA, iso, rows, run


def orca_input(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, keyword in [('hcn', ' NBO'), ('no-nbo', '')]:
        text = f"""! PBE def2-TZVP VeryTightSCF NoRI NoCOSX DEFGRID3 NoSym NoAutoStart NMR{keyword}
%maxcore 2000
%method
 AngularGrid 7
 IntAcc 7
 GridPruning 0
 Z_GridXC 7
 Z_IntAccXC 7
 Z_Tol 1e-10
 XMuePBE 0.2195149727645171
 CBetaPBE 0.06672455060314922
end
* xyz 0 1
H 0 0 0
C 1.06 0 0
N 2.23 0 0
*
"""
        (directory/f'{name}.inp').write_text(text)


def residual(x, ref):
    """Compare both atoms, all displayed diagonals, equal CH bonds counted once."""
    o = x[0].orbitals
    cols = [2, 0, 1][:len(ref['C']['total'])]
    groups = rows(o)
    terms = np.diagonal(x[0].lewis(), axis1=-2, axis2=-1)[:, :, cols]
    tails = np.diagonal(x.non_lewis(), axis1=-2, axis2=-1)[:, cols]
    errors = []
    for key, ids in groups.items():
        if key == 'CH':
            ids = [i for i in range(o.nlewis) if o.atoms[i] in ((0, 2), (0, 3))]
            values = terms[:, ids].mean(axis=1)
        else:
            values = terms[:, ids].sum(axis=1)
        errors.append(values - np.array([ref[k][key] for k in 'CO']))
    errors.append(tails - np.array([ref[k]['non_lewis'] for k in 'CO']))
    return np.ravel(errors)


def direct_xx(mf, field):
    """Build the oxygen xx matrix of terms via the AO densities, Eqs. 6, 10, 14, 15."""
    x = ncs.ncs(mf, atoms=[1], origin=np.zeros(3))
    occ = mf.mo_occ > 0
    co, cv = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
    d0 = mf.make_rdm1()
    f1, s1 = (field.f1 + field.induced)[0, 0], field.s1[0]
    c1 = np.empty_like(co)
    for k, energy in enumerate(mf.mo_energy[occ]):
        w = (cv / (energy - mf.mo_energy[~occ])) @ cv.T
        c1[:, k] = (w @ (f1 - energy*s1) - .25*d0 @ s1) @ co[:, k]
    h2, h1 = nmr._shielding_operators(mf.mol, x.coords[0])
    o = x[0].orbitals
    b = o.coeff
    d = o.nlmo()['coeff'][:, :o.nlewis]
    d1 = c1 @ (co.T @ mf.get_ovlp() @ d)
    a = b.T @ mf.get_ovlp() @ d
    u, v = np.empty_like(a), np.empty_like(a)
    for j in range(o.nlewis):
        for n in range(len(b)):
            rho0 = 2*a[n, j] * np.outer(b[:, n], d[:, j])
            z = 2*a[n, j] * np.outer(b[:, n], d1[:, j])
            u[n, j] = nmr.PPM * np.sum(rho0 * h2[0, 0].T)
            v[n, j] = nmr.PPM * np.sum((z - z.T) * h1[0])
    du = abs(u - x[0].pairs['unperturbed'][0, 0, 0]).max()
    dv = abs(v - x[0].pairs['induced'][0, 0, 0]).max()
    print(f'  {u.size} explicit AO traces, max errors {du:.3g} (u), {dv:.3g} (i) ppm')
    if max(du, dv) > 1.e-7:
        raise AssertionError('Ditchfield AO trace differs from the MO contraction')


def article(mf, ref, field):
    base = ncs.ncs(mf, atoms=[0, 1])
    e = residual(base, ref)
    shift = ncs.ncs(mf, atoms=[0, 1], result=base.nbo, origin=base.origin+[0, 0, 1])
    slope = residual(shift, ref) - e
    dz = -e @ slope / (slope @ slope) if np.linalg.norm(slope) > 1.e-9 else 0.
    print(f'  center of charge z={base.origin[2]:.8f} bohr, max |d/dz|={abs(slope).max():.6f}')
    print(f'  least-squares axial shift {dz:.5f} bohr, remaining max {max(abs(e+dz*slope)):.6f} ppm')
    print('  Oxx total, diagonal parents, other Lewis in occupied NLMOs, all remaining tails')
    n = base[0].orbitals.nlewis
    terms = base[0].pairs['total'][1, 0, 0]
    print(f'  {terms.sum():.6f} {np.trace(terms):.6f} '
          f'{terms[:n].sum()-np.trace(terms):.6f} {terms[n:].sum():.6f}')
    print('  method       projected  rotation    Oxx-tail       max       rms    total change')
    for nao in ('reed', 'core_first'):
        for projected in (False, True):
            for method in ('polar', 'jacobi'):
                x = ncs.ncs(mf, atoms=[0, 1], nao_method=nao, project_1c=projected,
                            nlmo_method=method)
                e = residual(x, ref)
                diff = abs(x.total-base.total).max()
                print(f'  {nao:11s}  {str(projected):9s}  {method:7s} '
                      f'{x.non_lewis()[1, 0, 0]:11.5f} {max(abs(e)):9.5f} '
                      f'{np.mean(e**2)**.5:9.5f}  {diff:.2g}')
    direct_xx(mf, field)


def hcn(mf, ref):
    for nao in ('reed', 'core_first'):
        for method, proj in (('polar', False), ('jacobi', True)):
            x = ncs.ncs(mf, nao_method=nao, nlmo_method=method, project_1c=proj)
            o = x[0].orbitals
            def s_weight(i):
                return sum(w*z[0] for w, z in zip(o.polarization(i), o.character(i)))
            order = [0, 1, 2, 3, *sorted((4, 5, 6), key=s_weight)]
            lewis, tails = (iso(t).T[order] for t in (x[0].lewis(), x[0].non_lewis()))
            diff = max(abs(lewis-ref['lewis']).max(), abs(tails-ref['non_lewis']).max())
            print(f'  {nao}, {method}, projection={proj}, largest error {diff:.5f} ppm')
            print('    core diagonals, n(N), NL sum and total')
            print(np.vstack((lewis[:3], tails.sum(axis=0), iso(x.total))).round(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orca-input', type=Path)
    args = parser.parse_args()
    if args.orca_input is not None:
        orca_input(args.orca_input)
        return
    for name in ['CO', 'H2CO', 'H2CO-116deg31min', 'HCN']:
        ref = DATA['HCN'] if name == 'HCN' else DATA['article'][name.partition('-')[0]]
        if '-' in name:
            theta = np.deg2rad((116+31/60)/2)
            y, z = 1.1161*np.sin(theta), -1.1161*np.cos(theta)
            ref = dict(ref, atom=f'C 0 0 0; O 0 0 1.2078; H 0 {y} {z}; H 0 {-y} {z}')
        mf = run(ref)
        xp, kind, rsh, _ = nmr._prepare(mf, 1.e-10, 80, london=True)
        field = nmr._london_response(mf, xp, kind, rsh, 1.e-10, 80, 4096)
        print(f'{name} E={mf.e_tot:.12f} Eh, CPHF residual {field.residual:.3g}')

        # Reuse only within this exact reference. Neither the SCF state nor the
        # magnetic perturbation depends on the choice of orbitals for analysis.
        def reuse(scf, *_, original=mf, saved=field):
            if scf is not original:
                raise ValueError('another SCF state needs its own response')
            return saved

        with patch.object(ncs, '_london_response', reuse):
            if name == 'HCN':
                hcn(mf, ref)
            else:
                article(mf, ref, field)


if __name__ == '__main__':
    main()
