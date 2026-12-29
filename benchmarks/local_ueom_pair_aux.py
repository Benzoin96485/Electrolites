"""A controlled zero-population change to the NH2 SOMO auxiliary domain."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.cc.dfuccsd import DFUCCSD

from electrolites import local_ueom as le, local_ueom_pair as pair
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from .local_ueom import ATOM, AUX, UNCUT
from .local_ueom_pair_scan import SCAN


OUT = SCAN.with_name('local_ueom_pair_aux.json')


class _AllAux(CPUUDLPNO):
    """Local control, including every fitting function in each domain."""

    def domains(self, mkn, do):
        d = super().domains(mkn, do)
        d.lmo_riatoms = [np.arange(self.mol.natm) for _ in range(self.n)]
        d.lmo_ribfs = [np.arange(self.auxmol.nao) for _ in range(self.n)]
        return d


def run(archive):
    frame = json.loads(archive.read_text())['records']['6-31g']['frames']['minimum']
    mf = scf.UHF(gto.M(atom=ATOM, basis='6-31g', spin=1, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('unconverged UHF')
    original = np.array(frame)
    altered = original.copy()
    lo, hi = mf.mol.aoslice_by_atom()[-1, -2:]
    altered[lo:hi, -1] = 0.
    change = float(abs(altered-original).max())
    if change > 1e-10:
        raise ValueError('the last hydrogen has an appreciable SOMO amplitude')
    results = dict(atom=ATOM, source=original[lo:hi, -1].tolist(), change=change)
    for name, cls, c in [('saved', CPUUDLPNO, original), ('zero', CPUUDLPNO, altered),
                         ('restored', _AllAux, altered)]:
        d = cls(mf, reference='qro', c_lmo=c, auxbasis=AUX, triples=None,
                E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **UNCUT)
        d.kernel()
        ref = pair.from_dlpno(d)
        space = ref.local_space('alpha')
        if space.size != space.sector_size:
            raise RuntimeError('incomplete IP space')
        p = pair.Problem(ref, 'IP', mode='projected')
        roots = p.solve_local(space, 2, method='dense')
        single = d.n-1
        info = dict(somo=single, population=float(d.mkn[2, single]),
                    aux_somo_diagonal=len(d.ribfs[d.pl.ij[single, single]]),
                    reduced_pairs=[list(map(int, ij)) for ij, q in zip(d.pl.pairs, d.ribfs)
                                   if len(q) != d.auxmol.nao],
                    reference=ref.e_reference, energy=roots.energies.tolist())
        results[name] = info
        if name == 'saved':
            cc = DFUCCSD(ref.cc._scf, frozen=1)
            cc.with_df.auxbasis = AUX
            cc.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
            if not cc.converged:
                raise RuntimeError('unconverged canonical reference')
            target = le.Problem(cc, 'IP').solve(le.full_space(cc, 'alpha'), 2, method='dense')
            results['canonical'] = dict(reference=cc.e_tot, energy=target.energies.tolist())
        if name != 'zero':
            np.testing.assert_allclose(roots.energies, target.energies, atol=1e-8, rtol=0.)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', type=Path, default=SCAN)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(run(args.scan), indent=2)+'\n'
    if args.out:
        args.out.write_text(data)
    print(data)
