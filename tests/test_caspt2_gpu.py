"""FIC-CASPT2 on the GPU (``electrolites.caspt2_gpu``):

1. against the brute-force full-determinant-space reference
   (``mrpt2_ref``) on CASCI references, closed and open shell: CASPT2-D
   per class, coupled CASPT2, real and imaginary shifts;
2. against ORCA 6.1.1 (FIC_CASPT2, NoRI, NoFrozenCore; numbers copied
   from the outputs): CH2 triplet CAS(4,4)/STO-3G with no, real (0.2),
   imaginary (0.2) and IPEA (0.25) shifts; CH2 triplet CAS(4,4) and N2
   CAS(6,6) in cc-pVDZ, with and without the IPEA shift and with the
   core frozen (ORCA FrozenCore);
3. the density-fitted path on a GPU DF-CASSCF reference;
4. every GPU term through cuTENSOR (``mrpt2_sym.CUTENSOR_MIN = 0``) on
   the brute-force and DF cases: same energies as the einsum path;
5. the H class in blocks of virtuals (``h_class='blocks'``, eliminated
   from the equations) on every ORCA case and the DF case: same class
   energies as with it stored;
6. the active strings streamed in many blocks (small ``max_bytes``) equal
   the one-block ones: CASPT2, Dyall and transition strings, random
   CAS(6,6) and CAS(7,7) vectors; the CAS(6,6) CASPT2 strings (only
   r <= s of <T|E_rs|V> computed, the rest by symmetry) and the
   multistate transition strings with F (``transition_active_strings``)
   against dense CI-space matrices.

    python tests/test_caspt2_gpu.py
"""
import time

from pyscf import gto, scf, mcscf

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_sym as M
from electrolites import mrpt2_ref as R

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


def run(mc, **kw):
    pt = C.CASPT2(mc)
    pt.verbose = 0
    # per-class energies and norms are linear in the PCG error (only the
    # total E2 is a Hylleraas functional): tight unless asked otherwise
    pt.conv_tol = 1e-10
    for k, v in kw.items():
        setattr(pt, k, v)
    pt.kernel()
    return pt


# ------------------------------------------------ 1. brute force
CH4 = """C 0.02 -0.01 0.03
H 0.63 0.62 0.64
H -0.66 -0.61 0.60
H -0.62 0.65 -0.63
H 0.60 -0.64 -0.69"""
# the brute force's linear-dependence convention (scaled metric, 1e-10)
BF = dict(metric='molcas', thresh=1e-10, dthresh=0., spin_project=False)
for label, spin, nelecas in (('CH4 CASCI(4,4) singlet', 0, (2, 2)),
                             ('CH4 CASCI(4,4) triplet', 2, (3, 1))):
    print(label + ' vs brute force')
    mol = gto.M(atom=CH4, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4, nelecas)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    ref = R.Reference(mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas, nelecas)
    S, B, V = ref.build('caspt2')
    _, cls = R.solve(S, B, V, coupled=False)
    pt = run(mc, **BF)
    err = max(abs(pt.e_class_d[k] - cls[k]) for k in cls)
    report('CASPT2-D per class', err < 1e-11, f'{err:.1e}')
    e2, _ = R.solve(S, B, V)
    report('coupled CASPT2', abs(pt.e_corr - e2) < 1e-10,
           f'{pt.e_corr - e2:.1e}')
    e2, _ = R.solve(S, B, V, shift=0.3)
    pt = run(mc, shift=0.3, **BF)
    report('coupled CASPT2, real shift 0.3', abs(pt.e_corr - e2) < 1e-10,
           f'{pt.e_corr - e2:.1e}')
    for sh in ('shift', 'imag_shift'):
        e2, _ = R.solve(S, B, V, coupled=False, **{sh: 0.3})
        pt = run(mc, coupled=False, **{sh: 0.3}, **BF)
        report(f'CASPT2-D, {sh} 0.3', abs(pt.e_corr - e2) < 1e-11,
               f'{pt.e_corr - e2:.1e}')
    cut, M.CUTENSOR_MIN = M.CUTENSOR_MIN, 0
    pt = run(mc, shift=0.3, imag_shift=0.1, **BF)
    M.CUTENSOR_MIN = cut
    pe = run(mc, shift=0.3, imag_shift=0.1, **BF)
    report('all terms via cuTENSOR (shifts 0.3/0.1i)',
           abs(pt.e_corr - pe.e_corr) < 1e-12, f'{pt.e_corr - pe.e_corr:.1e}')

# ------------------------------------------------ 2. ORCA
CH2 = """C 0.0 0.0 0.1
H 0.0 0.98 -0.55
H 0.0 -0.98 -0.55"""
N2 = """N 0 0 0
N 0 0 1.12"""
# (label, atom, basis, spin, (nel, norb), E(CASSCF), [(options, E2, tol)])
# Tolerances: the CASSCF agrees to ~2e-9; the IPEA shift depends on the
# raw functions it is added to (B, F to ~4e-7 here) and on the
# orientation of degenerate active orbitals (N2's pi pairs).
ORCA = [
    ('CH2 triplet CAS(4,4)/STO-3G', CH2, 'sto-3g', 2, (4, 4), -38.422116072,
     [({}, -0.02833475735911, 1e-8),
      ({'shift': 0.2}, -0.02811321025936, 1e-8),
      ({'imag_shift': 0.2}, -0.02833128954970, 1e-8),
      ({'ipea': 0.25}, -0.02693945784038, 1e-6)]),
    ('CH2 triplet CAS(4,4)/cc-pVDZ', CH2, 'cc-pvdz', 2, (4, 4), -38.913270990,
     [({}, -0.10333090075660, 2e-8),
      ({'nfrozen': 1}, -0.10146175963532, 2e-8),
      ({'ipea': 0.25}, -0.09855378462106, 2e-6)]),
    ('N2 CAS(6,6)/cc-pVDZ', N2, 'cc-pvdz', 0, (6, 6), -109.090719613,
     [({}, -0.16906597309773, 1e-8),
      ({'nfrozen': 2}, -0.16488541929972, 1e-8),
      ({'ipea': 0.25}, -0.16752529499425, 5e-6)]),
]
for label, atom, basis, spin, (ne, no), ecas, runs in ORCA:
    print(label + ' vs ORCA 6.1.1')
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, no, ne)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.max_cycle_macro = 200
    s = spin / 2
    mc.fix_spin_(ss=s * (s + 1))
    mc.kernel()
    report('E(CASSCF)', abs(mc.e_tot - ecas) < 5e-9, f'{mc.e_tot - ecas:.1e}')
    for opts, e2, tol in runs:
        t0 = time.time()
        pt = run(mc, **opts)
        name = ', '.join(f'{k} {v}' for k, v in opts.items()) or 'no shift'
        report(f'E2 ({name})', abs(pt.e_corr - e2) < tol,
               f'{pt.e_corr - e2:+.1e}  ({time.time() - t0:.1f} s)')
        pb = run(mc, h_class='blocks', h_block_size=2, conv_tol=1e-11,
                 **opts)
        ps = run(mc, conv_tol=1e-11, **opts)
        err = max(abs(pb.e_class[k] - ps.e_class[k]) for k in C.CLASSES)
        report('  same with H in blocks (per class)', err < 1e-11,
               f'{err:.1e}')

# ------------------------------------------------ 3. density fitting
print('N2 CAS(6,6)/cc-pVDZ, GPU DF-CASSCF reference')
from electrolites import casscf_gpu   # noqa: E402
mol = gto.M(atom=N2, basis='cc-pvdz', verbose=0)
mf = scf.RHF(mol).density_fit().run(conv_tol=1e-10)
mc = casscf_gpu.CASSCF(mf, 6, 6)
mc.conv_tol = 1e-10
mc.kernel()
pd = run(mc)
pe = run(mc, density_fit=False)
report('DF vs exact integrals (same orbitals)',
       abs(pd.e_corr - pe.e_corr) < 1e-4, f'{pd.e_corr - pe.e_corr:.1e}')
report('reference weight in (0.9, 1)', 0.9 < 1 / (1 + pd.norm) < 1,
       f'{1 / (1 + pd.norm):.4f}')
cut, M.CUTENSOR_MIN = M.CUTENSOR_MIN, 0
pc = run(mc)
M.CUTENSOR_MIN = cut
report('DF, all terms via cuTENSOR', abs(pc.e_corr - pd.e_corr) < 1e-11,
       f'{pc.e_corr - pd.e_corr:.1e}')
pb = run(mc, h_class='blocks', h_block_size=5)
report('DF, H in blocks', abs(pb.e_corr - pd.e_corr) < 1e-11
       and abs(pb.norm - pd.norm) < 1e-11, f'{pb.e_corr - pd.e_corr:.1e}')
# default PCG tolerance (1e-6; 1e-7 with a shift) and a loose one: the
# Hylleraas E2 (and the first-order shift correction) against 1e-10
for name, kw, tol in (
        ('', {}, 1e-11),
        (', H in blocks', {'h_class': 'blocks', 'h_block_size': 5}, 1e-11),
        (', shift 0.2', {'shift': .2}, 1e-10),
        (', imag_shift 0.1', {'imag_shift': .1}, 1e-10),
        ('', {'conv_tol': 1e-4}, 1e-8)):
    ref = run(mc, **{k: v for k, v in kw.items() if k != 'conv_tol'})
    pl = run(mc, **{'conv_tol': None, **kw})
    err = pl.e_corr - ref.e_corr
    report(f'E2 at PCG tol {pl.pcg_tol():.0e}{name} vs 1e-10',
           abs(err) < tol, f'{err:.1e}  ({pl.cycles} vs {ref.cycles} it)')

# ------------------------------------------------ 6. streamed strings
print('active strings in many blocks vs one')
import numpy as np                     # noqa: E402
import cupy as cp                      # noqa: E402
from pyscf.fci import cistring         # noqa: E402
rng = np.random.default_rng(3)
for n, nelec in ((6, (3, 3)), (7, (4, 3))):
    na, nb = (cistring.num_strings(n, k) for k in nelec)
    c, c2 = (x / np.linalg.norm(x) for x in rng.standard_normal((2, na, nb)))
    eps = np.sort(rng.standard_normal(n))
    h1 = rng.standard_normal((n, n))
    h1 = h1 + h1.T
    g = rng.standard_normal((n,) * 4)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    small = 3 * 8 * na * nb * 6          # a few vectors per block
    for label, fn in (
            ('CASPT2', lambda mb: C.active_strings(c, eps, n, nelec, mb)),
            ('Dyall', lambda mb: C.dyall_strings(c, h1, g, n, nelec, mb)[0]),
            ('transition',
             lambda mb: C.transition_strings(c, c2, n, nelec, mb))):
        a, b = fn(None), fn(small)
        err = max(float(abs(cp.asarray(a[k]) - cp.asarray(b[k])).max()
                        / max(1., float(abs(cp.asarray(a[k])).max())))
                  for k in a)
        report(f'CAS({sum(nelec)},{n}) {label} strings, blocked',
               err < 1e-13, f'{err:.1e}')
    if n != 6:
        continue
    # dense: E_pq and F = sum_w eps_w E_ww as CI-space matrices
    sp = R.FullSpace(n, nelec)
    nd = na * nb
    eye = np.eye(nd).reshape(nd, na, nb)
    em = np.zeros((n, n, nd, nd))
    for p in range(n):
        for q in range(n):
            em[p, q] = sp.apply(p, q, eye).reshape(nd, nd).T
    fm = np.einsum('w,wwij->ij', eps, em)

    def dense(bra, kinds, ket):
        v, shape = ket.ravel()[None], []
        for k in reversed(kinds):
            if k == 'E':
                v = np.moveaxis(np.tensordot(v, em, axes=([-1], [3])),
                                (-3, -2), (0, 1))
                shape = [n, n] + shape
            else:
                v = v @ fm.T
        return np.einsum('...i,i->...', v, bra.ravel()).reshape(shape)
    st = C.transition_active_strings(
        {(i, j): C._half_transition_strings(x, y, eps, n, nelec, small,
                                            same=i == j)
         for i, x in enumerate((c, c2)) for j, y in enumerate((c, c2))})
    act = C.active_strings(c, eps, n, nelec, small)
    err = max(float(abs(cp.asnumpy(cp.asarray(act[k])) - dense(c, k, c)).max())
              for k in act)
    err2 = max(float(abs(cp.asnumpy(cp.asarray(st[i, j][k]))
                         - dense((c, c2)[i], k, (c, c2)[j])).max())
               for i in range(2) for j in range(2) for k in st[i, j] if k)
    report(f'CAS({sum(nelec)},{n}) strings vs dense (single, transition)',
           max(err, err2) < 1e-13, f'{err:.1e} {err2:.1e}')

print(f'\n{len(fails)} failure(s)'
      + (': ' + ', '.join(fails) if fails else ''))
raise SystemExit(1 if fails else 0)
