"""Open-shell EOM-CCSD on the GPU (``electrolites.dfueom``; roadmap M2
correlation track item 11, plan row G09): EOM-IP, EOM-EA, EOM-EE
(spin-conserving) and spin-flip EOM-EE on DF-UCCSD amplitudes of UHF and
high-spin ROHF references.

The reference is PySCF's CPU ``pyscf.cc.eom_uccsd`` on a
``pyscf.cc.dfuccsd.UCCSD`` with the GPU amplitudes, the same orbitals and
the same RI basis. The checks:

1. **Sigma vectors and diagonals against PySCF**, on random trial
   vectors, for all four kinds; and the batched Davidson path (the ladders
   of several vectors in one slab pass) against one vector at a time. The
   diagonals include the four-virtual terms, which PySCF adds only from a
   stored ``eris.vvvv`` (its DF eris have none; the test gives it the
   fitted one).
   - NH2 (cc-pVDZ): exact UHF, all electrons; exact ROHF, frozen 1s.
   - CH2 triplet (cc-pVDZ): DF-UHF, frozen 1s; DF-ROHF, all electrons.
   - FeCl4- (S = 5/2, def2-SVP): DF-UHF, frozen core.
   - Full mode adds [Fe(H2O)6]3+ (S = 5/2, def2-SVP, 19 atoms, frozen
     core) on a DF-ROHF: the second size and second metal complex.
2. **Roots against PySCF** (``ipccsd``, ``eaccsd``, ``eomee_ccsd``,
   ``eomsf_ccsd``, ``eeccsd``; the lowest 4, conv_tol 1e-13 on both
   sides): every GPU eigenpair is an eigenpair of PySCF's sigma, and the
   roots match an independent PySCF Davidson solve (8 starting vectors,
   4 roots, fitted four-virtual terms, 1e-9 residual tolerance) for NH2 (UHF and ROHF)
   and CH2 (DF-UHF); full mode adds FeCl4-.
3. **Closed-shell limit** against the restricted GPU EOM (``eom_gpu`` on
   ``DFCCSD``) on water: each IP and EA root twice (alpha and beta), the
   spin-conserving EE roots = singlets and triplets, each spin-flip root
   twice (M_s = -1 and +1) = triplets; and the restricted DF EOM-EA sigma
   vector against PySCF's ``dfccsd`` (``eom_gpu`` formed part of its W_vvvo
   from exact integrals before this item).
4. **Refusals**: left EE eigenvectors, partitioned EOM.

    python tests/test_dfueom.py [quick]     # quick: no [Fe(H2O)6]3+,
                                            # no FeCl4- roots
    # Alternatively run the full suite as three independent jobs:
    python tests/test_dfueom.py [small|fecl4|feaq]
"""
import sys
import time

import numpy as np
import cupy as cp

from pyscf import gto, df, lib
from pyscf import scf as hscf
from pyscf.cc import dfuccsd as hdfuccsd
from pyscf.cc import eom_uccsd as heom
from pyscf.data.elements import chemcore

from electrolites.dfuccsd import DFUCCSD                  # noqa: E402
from electrolites import dfueom                           # noqa: E402

fails = []
mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
if mode not in ('full', 'quick', 'small', 'fecl4', 'feaq'):
    raise SystemExit('expected full, quick, small, fecl4 or feaq')
QUICK = mode == 'quick'
MOLS = 'benchmarks/molecules/'


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def distorted(path_or_atoms, amp=0.05, seed=7):
    """atoms (from an xyz file or a list), each displaced by up to amp
    Angstrom, so that no symmetry protects a wrong term"""
    if isinstance(path_or_atoms, str):
        lines = open(path_or_atoms).read().splitlines()[2:]
        atoms = [[ln.split()[0], [float(x) for x in ln.split()[1:4]]]
                 for ln in lines if ln.strip()]
    else:
        atoms = [[s, list(c)] for s, c in path_or_atoms]
    rng = np.random.default_rng(seed)
    for a in atoms:
        a[1] = list(np.asarray(a[1]) + rng.uniform(-amp, amp, 3))
    return atoms


def hexaaqua(metal='Fe', r=2.0, roh=0.97, hoh=105.):
    th = np.radians(hoh / 2)
    atoms = [[metal, [0., 0., 0.]]]
    for u, v in ((0, 1), (1, 2), (2, 0)):
        for sgn in (1, -1):
            o = np.zeros(3)
            o[u] = sgn * r
            atoms.append(['O', list(o)])
            for s2 in (1, -1):
                h = o.copy()
                h[u] += sgn * roh * np.cos(th)
                h[v] += s2 * roh * np.sin(th)
                atoms.append(['H', list(h)])
    return atoms


NH2 = distorted([['N', [0., 0., 0.]], ['H', [0., 0.80, 0.62]],
                 ['H', [0., -0.80, 0.62]]])
CH2 = distorted([['C', [0., 0., 0.]], ['H', [0., 0.99, 0.62]],
                 ['H', [0., -0.99, 0.62]]])
WATER = distorted([['O', [0., 0., 0.117]], ['H', [0., 0.757, -0.467]],
                   ['H', [0., -0.757, -0.467]]])
FECL4 = distorted(MOLS + 'tmc_fecl4.xyz')
FEAQ = distorted(hexaaqua(), amp=0.03)

KINDS = (('IP', 'EOMIP', heom.EOMIP, None),
         ('EA', 'EOMEA', heom.EOMEA, None),
         ('EE', 'EOMEESpinKeep', heom.EOMEESpinKeep, 0),
         ('SF', 'EOMEESpinFlip', heom.EOMEESpinFlip, 1))
ROOTS = (('ipccsd', 'EOMIP', heom.EOMIP), ('eaccsd', 'EOMEA', heom.EOMEA),
         ('eomee_ccsd', 'EOMEESpinKeep', heom.EOMEESpinKeep),
         ('eomsf_ccsd', 'EOMEESpinFlip', heom.EOMEESpinFlip),
         ('eeccsd', 'EOMEE', heom.EOMEE))


def host_scf(mol, rohf=False, jk=None):
    def build(cls):
        m = cls(mol)
        if jk:
            m = m.density_fit(auxbasis=jk)
        m.conv_tol, m.conv_tol_grad, m.max_cycle = 1e-12, 1e-10, 300
        return m
    mf = build(hscf.UHF)
    mf.kernel()
    if rohf:
        dm = mf.make_rdm1()
        mf = build(hscf.ROHF)
        mf.kernel(dm0=dm)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    g = abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max()
    assert g < 1e-8, f'host SCF not converged (max |g| {g:.1e})'
    return mf, mf.to_gpu()


def gpu_cc(mfg, frozen, tol=(1e-11, 1e-9)):
    mc = DFUCCSD(mfg, frozen=frozen or None)
    mc.conv_tol, mc.conv_tol_normt = tol
    mc.max_cycle = 200
    mc.verbose = 0
    t = time.perf_counter()
    mc.kernel()
    assert mc.converged
    return mc, time.perf_counter() - t


def host_ref(mfh, mc, frozen):
    """PySCF CPU DF-UCCSD with the GPU amplitudes, orbitals and RI basis"""
    mfu = hscf.addons.convert_to_uhf(mfh) if mfh.istype('ROHF') else mfh
    r = hdfuccsd.UCCSD(mfu, frozen=frozen or None, mo_coeff=mc.mo_coeff,
                       mo_occ=mc.mo_occ)
    r.with_df = df.DF(mfh.mol, auxbasis=df.make_auxbasis(mfh.mol,
                                                         mp2fit=True))
    r.conv_tol = mc.conv_tol
    r.verbose = 0
    r.t1, r.t2, r.e_corr = mc.t1, mc.t2, mc.e_corr
    return r


def host_diag(he, hi, eris):
    """PySCF's diagonal with the four-virtual terms, which it adds only
    from a stored eris.vvvv (DF eris have none): give it the fitted one"""
    vvl, VVL = np.asarray(eris.vvL), np.asarray(eris.VVL)
    eris.vvvv, eris.vvVV, eris.VVVV = vvl @ vvl.T, vvl @ VVL.T, VVL @ VVL.T
    try:
        return he.get_diag(hi)
    finally:
        eris.vvvv = eris.vvVV = eris.VVVV = None


def check_sigma(label, mc, r, seed=3):
    """sigma vectors and diagonals of all kinds against PySCF; the batched
    Davidson matvec (2 vectors, ladders in one pass) against one by one"""
    eris = r.ao2mo()
    rng = np.random.default_rng(seed)
    for tag, name, hcls, di in KINDS:
        ge = getattr(dfueom, name)(mc)
        t = time.perf_counter()
        gi = ge.make_imds()
        tg = time.perf_counter() - t
        he = hcls(r)
        t = time.perf_counter()
        hi = he.make_imds(eris)
        th = time.perf_counter() - t
        hd = host_diag(he, hi, eris)
        if di is not None:
            hd = hd[di]
        gd = cp.asnumpy(ge.get_diag(gi))
        dd = abs(gd - hd).max() / abs(hd).max()
        v = rng.standard_normal((2, ge.vector_size()))
        hv = np.array([he.matvec(x, hi) for x in v])
        gv = np.array([ge.matvec(x, gi) for x in v])
        ds = abs(gv - hv).max() / abs(hv).max()
        # the Davidson path: both vectors' ladders in one batch
        _, gb = dfueom._sigma_batch(ge, gi, cp.asarray(v))
        db = abs(cp.asnumpy(gb) - gv).max() / abs(hv).max()
        report(f'{label}: {tag} sigma (rel.)', ds < 1e-11,
               f'{ds:.1e}; batched {db:.1e}; diag {dd:.1e} (imds GPU '
               f'{tg:.2f} s, PySCF {th:.2f} s)')
        if db >= 1e-12:
            fails.append(f'{label}: {tag} batched sigma')
        if dd >= 1e-11:
            fails.append(f'{label}: {tag} diagonal')
        he = hi = ge = gi = None


def spin_flip_starts(obj, imds, diag, nroots):
    """Low-diagonal singles block of the CPU spin-flip Jacobian.

    This block has two independent spin sectors. Check its action against
    PySCF before using it for the starts and the preconditioner. The full
    PySCF operator, including all doubles, is unchanged.
    """
    import scipy.linalg
    oa, ob = obj.nocc
    va, vb = (m - o for m, o in zip(obj.nmo, obj.nocc))
    sub = np.sort(np.argsort(diag[:oa*vb + ob*va])[:384])
    h = np.zeros((len(sub), len(sub)))
    for start, size, nv, w, foo, fvv in (
            (0, oa*vb, vb, imds.woVVo, imds.Fooa, imds.Fvvb),
            (oa*vb, ob*va, va, imds.wOvvO, imds.Foob, imds.Fvva)):
        rows = np.flatnonzero((sub >= start) & (sub < start+size))
        i, a = np.divmod(sub[rows] - start, nv)
        block = np.asarray(w)[i, a[:, None], a, i[:, None]]
        block += fvv[a[:, None], a] * (i[:, None] == i)
        block -= foo[i, i[:, None]] * (a[:, None] == a)
        h[np.ix_(rows, rows)] = block
    v = np.zeros_like(diag)
    v[sub] = np.random.default_rng(0).standard_normal(len(sub))
    np.testing.assert_allclose(obj.matvec(v, imds)[sub], h @ v[sub],
                               atol=1e-10, rtol=0)
    w, c = scipy.linalg.eig(h)
    idx = np.flatnonzero(abs(w.imag) < 1e-10)
    idx = idx[np.argsort(w.real[idx])[:2*nroots]]
    x0 = np.zeros((len(idx), len(diag)))
    x0[:, sub] = c[:, idx].real.T

    def precond(x, e, v):
        trial = x / (e - diag + 1e-12)
        # At the initial projection e is an eigenvalue of h itself.
        # Avoid inverting the singular block on that iteration.
        if min(abs(e-w)) > 1e-10:
            trial[sub] = scipy.linalg.solve(np.eye(len(h))*e - h, x[sub])
        return trial

    return list(x0), precond


def host_roots(obj, imds, diag, nroots):
    """Independent PySCF solve with extra starts and room before a restart.

    The default Davidson can leave all four FeCl4- spin flips unconverged
    even at 100 iterations. Do not count such a comparison as zero error.
    All starts come from the CPU operator, never a GPU eigenvector.
    """
    mv, _ = obj.gen_matvec(imds, diag=diag)
    if isinstance(obj, heom.EOMEESpinFlip) and diag.size > 10**6:
        x0, precond = spin_flip_starts(obj, imds, diag, nroots)
    else:
        x0 = obj.get_init_guess(2 * nroots, False, diag)

        def precond(x, e, v):
            return x / (e - diag + 1e-12)

    space = 212 if isinstance(obj, heom.EOMEESpinKeep) and diag.size > 10**6 else 100
    conv, e, _ = lib.davidson_nosym1(
        mv, x0, precond, tol=1e-13,
        tol_residual=1e-9, lindep=1e-24, max_space=space, max_cycle=320,
        max_memory=38000, nroots=nroots)
    return np.asarray(e), np.asarray(conv)


def check_roots(label, mc, r, nroots=4):
    """Compare sorted spectra with multiplicity, and every normalized GPU
    eigenpair against the appropriate PySCF matvec. The reference for
    eeccsd is the union of both independently solved host spin blocks.
    """
    eris = r.ao2mo()
    ref, cache = {}, {}
    for meth, name, hcls in ROOTS:
        ge = getattr(mc, name)()
        ge.conv_tol = 1e-13
        if mc.mol.spin == 5 and name.startswith('EOMEE'):
            ge.max_space, ge.max_cycle = 64, 400
        t = time.perf_counter()
        eg, vg = ge.kernel(nroots)
        tg = time.perf_counter() - t
        eg = np.atleast_1d(eg)
        vg = [vg] if nroots == 1 else vg
        t = time.perf_counter()
        if name != 'EOMEE':
            he = hcls(r)
            tag = ge._kind
            if tag == 'EE-SF':
                hi, hd = cache['EE'][1:]
            else:
                hi = he.make_imds(eris)
                hd = host_diag(he, hi, eris)
            cache[tag] = he, hi, hd
            diag = hd[int(tag == 'EE-SF')] if tag.startswith('EE') else hd
            eh, ch = host_roots(he, hi, diag, nroots)
            ref[tag] = eh, ch
            tags = [tag] * nroots
        else:
            eh, ch = (np.concatenate([ref['EE'][i], ref['EE-SF'][i]])
                      for i in range(2))
            tags = ge.sectors
        th = time.perf_counter() - t
        order = np.argsort(eh)[:nroots]
        eh, ch = eh[order], ch[order]
        residuals = []
        for e, v, sector in zip(eg, vg, tags, strict=True):
            o, oi, _ = cache[sector]
            residuals.append(np.linalg.norm(o.matvec(v, oi) - e * v)
                             / np.linalg.norm(v))
        res = np.max(residuals)
        d = np.max(abs(np.sort(eg) - eh)) if len(eg) == len(eh) else np.inf
        cg = np.atleast_1d(ge.converged)
        ok = (len(eg) == len(cg) == len(ch) == nroots and cg.all()
              and ch.all() and d < 1e-8 and res < 1e-8)
        if name == 'EOMEE':
            ok = ok and all(np.all(c) for c in ge.block_converged)
        report(f'{label}: {meth} roots', ok,
               f'{d:.2e} (|r| {res:.2e}; converged GPU {cg.sum()}/{nroots}, '
               f'PySCF {ch.sum()}/{nroots}; lowest {eg[0]:.8f}; '
               f'GPU {tg:.1f} s, CPU solve/merge {th:.1f} s)')
        if not ok:
            print('  GPU', eg, cg, 'PySCF', eh, ch, 'residuals', residuals)
        if name in ('EOMIP', 'EOMEA'):
            cache.pop(ge._kind)


# ------------------------------------------------------------------ 1, 2
print('1. Sigma vectors and diagonals against PySCF eom_uccsd; '
      '2. roots against PySCF')
cases = [
    ('NH2 cc-pVDZ, exact UHF, all electrons', NH2, 'cc-pvdz', 0, 1,
     False, None, 0, True),
    ('NH2 cc-pVDZ, exact ROHF, frozen 1s', NH2, 'cc-pvdz', 0, 1, True,
     None, 1, True),
    ('CH2 (S=1) cc-pVDZ, DF-UHF, frozen 1s', CH2, 'cc-pvdz', 0, 2, False,
     'cc-pvdz-jkfit', 1, True),
    ('CH2 (S=1) cc-pVDZ, DF-ROHF, all electrons', CH2, 'cc-pvdz', 0, 2,
     True, 'cc-pvdz-jkfit', 0, False),
    ('FeCl4- (S=5/2) def2-SVP, DF-UHF, frozen core', FECL4, 'def2-svp', -1,
     5, False, 'def2-universal-jkfit', -1, not QUICK),
]
if not QUICK:
    cases.append(('[Fe(H2O)6]3+ (S=5/2) def2-SVP, DF-ROHF, frozen core',
                  FEAQ, 'def2-svp', 3, 5, True, 'def2-universal-jkfit', -1,
                  False))
if mode in ('small', 'fecl4', 'feaq'):
    cases = {'small': cases[:4], 'fecl4': cases[4:5], 'feaq': cases[5:]}[mode]
for label, atoms, basis, charge, spin, rohf, jk, frozen, roots in cases:
    mol = gto.M(atom=atoms, basis=basis, charge=charge, spin=spin,
                verbose=0)
    if frozen == -1:
        frozen = chemcore(mol)
    mfh, mfg = host_scf(mol, rohf, jk)
    mc, tg = gpu_cc(mfg, frozen)
    r = host_ref(mfh, mc, frozen)
    check_sigma(label, mc, r)
    if roots:
        check_roots(label, mc, r)
    r = mc = None

if mode in ('fecl4', 'feaq'):
    print(f'{len(fails)} failure(s)', fails)
    sys.exit(int(bool(fails)))

# ------------------------------------------------------------------ 3
print('3. Closed-shell limit against the restricted GPU EOM')
from electrolites.dfccsd import DFCCSD                    # noqa: E402
mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
mrh = hscf.RHF(mol)
mrh.conv_tol, mrh.conv_tol_grad = 1e-12, 1e-10
mrh.kernel()
rc = DFCCSD(mrh.to_gpu(), frozen=1)
rc.conv_tol, rc.conv_tol_normt, rc.max_cycle, rc.verbose = (1e-13, 1e-11,
                                                            200, 0)
rc.kernel()
mc, _ = gpu_cc(hscf.addons.convert_to_uhf(mrh).to_gpu(), 1,
               tol=(1e-13, 1e-11))
n = 3


def tight(obj):
    obj.conv_tol = 1e-13
    return obj


from electrolites import eom_gpu                          # noqa: E402
er = {'ip': np.atleast_1d(tight(eom_gpu.EOMIP(rc)).kernel(n)[0]),
      'ea': np.atleast_1d(tight(eom_gpu.EOMEA(rc)).kernel(n)[0]),
      's': np.atleast_1d(tight(eom_gpu.EOMEESinglet(rc)).kernel(n)[0]),
      't': np.atleast_1d(tight(eom_gpu.EOMEETriplet(rc)).kernel(n)[0])}
eu = {'ip': np.atleast_1d(tight(dfueom.EOMIP(mc)).kernel(2 * n)[0]),
      'ea': np.atleast_1d(tight(dfueom.EOMEA(mc)).kernel(2 * n)[0]),
      'ee': np.atleast_1d(tight(dfueom.EOMEESpinKeep(mc)).kernel(n)[0]),
      'sf': np.atleast_1d(tight(dfueom.EOMEESpinFlip(mc)).kernel(2 * n)[0])}
# IP, EA: alpha and beta; spin flip: M_s = -1 and +1 of each triplet
for k, rk, what in (('ip', 'ip', 'IP roots (each twice) = RHF'),
                    ('ea', 'ea', 'EA roots (each twice) = RHF'),
                    ('sf', 't', 'spin-flip EE (each twice) = RHF triplets')):
    d = max(abs(eu[k][0::2] - er[rk]).max(), abs(eu[k][1::2] - er[rk]).max())
    report(f'water: {what}', d < 1e-8, f'{d:.1e} ({er[rk][0]:.8f})')
# the restricted DF EOM-EA itself (its W_vvvo was partly exact before this
# item): sigma vector against PySCF's dfccsd EOM-EA
from pyscf.cc import dfccsd as hdfccsd, eom_rccsd       # noqa: E402
rh = hdfccsd.RCCSD(mrh, frozen=1)
rh.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
rh.verbose = 0
rh.t1, rh.t2 = cp.asnumpy(rc.t1), cp.asnumpy(rc.t2)
he = eom_rccsd.EOMEA(rh)
hi = he.make_imds(rh.ao2mo())
ge = eom_gpu.EOMEA(rc)
v = np.random.default_rng(5).standard_normal(he.vector_size())
hv = he.matvec(v, hi)
gv = np.asarray(ge.gen_matvec(ge.make_imds())[0]([v])[0])
d = abs(gv - hv).max() / abs(hv).max()
report('water: restricted DF EOM-EA sigma = PySCF dfccsd (rel.)', d < 1e-11,
       f'{d:.1e}')
he = hi = ge = None
ste = np.sort(np.hstack([er['s'], er['t']]))[:n]
d = abs(np.sort(eu['ee']) - ste).max()
report('water: spin-conserving EE = RHF singlets + triplets', d < 1e-8,
       f'{d:.1e}')

# ------------------------------------------------------------------ 4
print('4. Refusals')
for label, fn in (
        ('left EE eigenvectors refused',
         lambda: mc.EOMEESpinKeep().gen_matvec(left=True)),
        ('partitioned EOM refused',
         lambda: mc.eaccsd(nroots=1, partition='mp'))):
    try:
        fn()
        report(label, False, 'no exception')
    except NotImplementedError:
        report(label, True)

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails
                                       else ''))
sys.exit(1 if fails else 0)
