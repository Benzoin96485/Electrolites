"""Static transverse UCCSD spin response. See docs/M6_CC_TRANSVERSE.md.

The required mode distinguishes a spin-split Hamiltonian, a constrained
magnetization derivative and the finite part of a specified biased branch.
No open-shell isotropic or thermal average is assumed.
"""
from numbers import Real
import warnings

import numpy as np
from pyscf import gto
from pyscf.data import nist

from . import _cc_transverse as response
from . import cas_ramsey as fixed
from . import cc_magnetic as mag
from . import nmr

__all__ = ['spin_spin']


def _number(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
        raise ValueError(f'{name} must be finite and real')
    return float(x)


def _operators(st, terms, atoms):
    w = st.work
    sl = slice(int('fc' not in terms), None if 'sd' in terms else 1)
    ops = np.concatenate([nmr._spin_operators(w.mol, w.mol.atom_coord(a))[sl] for a in atoms])
    uniform = st.mf.get_ovlp()
    overlap = w.xp.asarray(uniform)
    for c in w.c:
        err = w.xp.max(abs(c.T @ overlap @ c-w.xp.eye(w.mol.nao)))
        if not float(err) < 1.e-8:
            raise ValueError('inconsistent reference orbitals and AO overlap')
    fields = response.flip(w, np.concatenate([ops, uniform[None]]))
    occ = mag._ao_density(w, w.occ)
    hf = np.einsum('aij,ij->a', ops, occ[0]-occ[1])
    cc = np.einsum('aij,ij->a', ops, st.dm[0]-st.dm[1])
    return fields, hf, cc


def _zero(response_fn, fields, hf, cc, spin, projected):
    """Analytic constant and residue of the specified Laurent expansion."""
    if not spin:
        return response_fn.kernel(fields[:-1]), None
    c = (cc if projected else hf)/spin
    coeff = response_fn.xp.asarray(c)
    v = fields[:-1]-coeff[:, None, None]*fields[-1]
    chi = response_fn.kernel(v)
    residue = -2*(np.outer(c, cc)+np.outer(cc, c)-spin*np.outer(c, c))
    return chi, residue


def _biased(response_fn, fields, cc, spin, mode, bias, check_tol, covariant):
    xy = response_fn.kernel(fields)
    raw = xy[:-1, :-1]
    c, u = xy[:-1, -1], float(xy[-1, -1])
    d = np.r_[cc, spin]
    defect = float(np.max(abs((-.5*bias)*xy[-1]-d)))/max(1., float(np.max(abs(d))))
    response_fn.info.update(uniform_self=u, uniform_cross=c, rotation_defect=defect)
    if covariant:
        response._check(defect, check_tol, 'uniform spin rotation')
    if mode == 'biased':
        return raw
    if abs(u) <= 1.e-10*max(1., float(np.max(abs(c)))):
        raise ValueError('cannot hold the transverse magnetization fixed at zero uniform response')
    response_fn.info['compensator'] = c/u
    return raw-np.outer(c, c)/u


def spin_spin(st, pairs=None, *, mode, bias=0., spin_axis=(0., 0., 1.),
              terms=('fc', 'sd'), g_factors=None, pole_tol=1.e-7, check_tol=1.e-7,
              max_memory=None):
    """FC, SD and both cross terms for a selected collinear CCSD state.

    Pass cc_magnetic.solve(mf) with all electrons correlated and a canonical
    RHF or UHF determinant. spin_axis is the electronic quantization axis.
    bias is b in -b S_z (Eh, spin only). The calculation follows the
    specified stationary branch, including when it is an excited state.

    mode='biased' uses a nonzero splitting and gives the energy Hessian.
    mode='constrained' at nonzero splitting holds the transverse correlated
    spin moment fixed by eliminating a uniform field.
    mode='projected' at zero splitting removes the uniform spin component
    from every field and constrains the left and right CC tangents using
    the uniform spin generator. For a truncated CCSD space this defines
    a constrained model, not an exact multiplet projection.
    mode='finite_part' requires zero splitting. For a complete singles and
    doubles space it projects the spin partner out of the CC equations.
    For a general relaxed UCCSD state it gives the formal finite part of
    the biased branch. Truncation can displace a spin pole very close to
    zero, making this coefficient large. Inspect diagnostics and compare
    several nonzero biases. See the document before using this mode.

    Return J (Hz) and K (1e19 T^2/J) tensors for ordered, zero-based pairs,
    plus their longitudinal and transverse components. The *_spin_* arrays
    retain the scalar spatial operator indices on the two sites. The
    transverse scalar multiplies I-nn^T, not twice this projector.
    pole_tol sets a minimum singular value in Eh, check_tol bounds
    relative equation and rotation errors. max_memory is in MB.
    """
    if not isinstance(st, mag.State) or st.method != 'ccsd':
        raise TypeError('use a cc_magnetic CCSD state')
    w, mol = st.work, st.work.mol
    if (mol.has_ecp() or mol._pseudo or np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)
            or any(getattr(st.mf, flag, None) is not None for flag in ('with_pressure', 'mm_mol'))):
        raise NotImplementedError('use an all-electron vacuum reference with point nuclei')
    if st.mf.get_hcore().ndim != 2:
        raise NotImplementedError('the input core Hamiltonian must be spin independent')
    if w.nf:
        raise NotImplementedError('frozen orbitals are excluded from transverse response')
    if len(w.spin) != 2*mol.nao:
        raise NotImplementedError('use complete common AO spaces for both spins')
    if mode not in ('biased', 'constrained', 'projected', 'finite_part'):
        raise ValueError("mode must be 'biased', 'constrained', 'projected' or 'finite_part'")
    bias = _number(bias, 'bias')
    zero = mode in ('projected', 'finite_part')
    if zero != (bias == 0.):
        raise ValueError('use zero bias for projected and finite_part only')
    axis = mag._spin_axis(spin_axis)
    if axis is None:
        raise ValueError('spin_axis must be specified')
    terms = (terms,) if isinstance(terms, str) else tuple(terms)
    if not terms or not set(terms) <= {'fc', 'sd'}:
        raise ValueError("terms must be chosen from 'fc' and 'sd'")
    spin = mol.spin
    if spin != int(np.sum(1-2*w.spin[:w.no])):
        raise ValueError('occupied spin labels disagree with the molecular spin')
    exact = min(w.no, len(w.spin)-w.no) <= 2
    projected = bool(zero and spin and exact)
    regular = bool(zero and spin and not exact)
    if spin < 0 or (not spin and not w.restricted and st.mf.spin_square()[0] > 1.e-8):
        raise NotImplementedError('use positive M_S or a spin-paired closed shell')
    if mode == 'constrained' and not spin:
        raise ValueError('constraining transverse magnetization requires nonzero M_S')
    anchor = regular and mode == 'projected'
    if regular and not anchor and not w.relaxed:
        raise NotImplementedError('a truncated open-shell finite part requires relaxed orbitals')
    pole_tol = fixed._positive(pole_tol, 'pole_tol')
    check_tol = fixed._positive(check_tol, 'check_tol')
    if pairs is not None:
        pairs = [(fixed._index(a, 'atom'), fixed._index(b, 'atom')) for a, b in pairs]
    pairs = nmr._pairs(mol, pairs)
    if not pairs:
        raise ValueError('at least one pair required')
    atoms = sorted({a for p in pairs for a in p})
    g = nmr.atom_gyro_list(mol)
    for i, f in (g_factors or {}).items():
        if fixed._index(i, 'g factor atom') >= mol.natm:
            raise ValueError('g factor atom out of range')
        g[i] = _number(f, 'nuclear g factor')
    nops = int('fc' in terms)+6*('sd' in terms)
    memory = fixed._positive(mol.max_memory if max_memory is None else max_memory, 'max_memory')
    need = response.budget(w, 1+len(atoms)*nops)
    if w.xp is not np:
        memory = min(memory, .85*w.xp.cuda.runtime.memGetInfo()[0]*1.e-6)
    if need > memory:
        raise MemoryError(f'transverse response needs about {need:.3g} MB, '
                          f'{memory:.3g} MB available')

    fields, hf, cc = _operators(st, terms, atoms)
    r = response.Response(w, bias, fields[-1], projected, regular, pole_tol, check_tol,
                          anchor=anchor)
    residue = None
    if anchor:
        c = r.xp.asarray(cc/spin)
        chi = r.kernel(fields[:-1]-c[:, None, None]*fields[-1])
        definition = 'constrained_spin_tangent'
    elif zero:
        if regular:
            warnings.warn("This is a formal Laurent coefficient of a truncated CCSD branch. "
                          "A displaced spin pole can dominate it. Use mode='projected' "
                          "for the constrained zero-field model.", RuntimeWarning, stacklevel=2)
        chi, residue = _zero(r, fields, hf, cc, spin, projected)
        definition = ('spin_partner_projection' if projected else 'hf_laurent_coefficient'
                      if regular else 'closed_shell')
    else:
        chi = _biased(r, fields, cc, spin, mode, bias, check_tol, w.relaxed or exact)
        definition = mode
    r.info.update(hf_spin_density=hf, cc_spin_density=cc)

    def sub(x):
        blocks = x.reshape(len(atoms), nops, len(atoms), nops)
        return np.array([blocks[atoms.index(i), :, atoms.index(j)] for i, j in pairs])

    raw = sub(chi)
    trans = fixed._spin_parts(raw, terms, np.eye(3)-np.outer(axis, axis))
    long, axial, names, err = mag._spin_pairs(w, pairs, terms, axis)
    trans['total'] = sum(trans.values())
    long['total'] = sum(long.values())
    out = dict(atoms=atoms, pairs=pairs, mode=mode, definition=definition, bias=bias,
               spin_axis=axis, spin_operators=names, g_factors=g, diagnostics=r.info,
               memory_mb=need, residual=max(st.residual, err, r.residual),
               backend='cpu' if w.xp is np else 'gpu')
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    gg = np.array([g[a]*g[b] for a, b in pairs])[:, None, None]
    for name, factor in (('K', unit/nist.NUC_MAGNETON**2*1.e-19), ('J', unit/nist.PLANCK*gg)):
        out[name+'_longitudinal'] = {t: factor*v for t, v in long.items()}
        out[name+'_transverse'] = {t: factor*v for t, v in trans.items()}
        out[name+'_spin_longitudinal'] = factor*axial
        out[name+'_spin_transverse'] = factor*raw
        out[name] = {t: out[name+'_longitudinal'][t]+out[name+'_transverse'][t]
                     for t in long}
        out[name+'_iso'] = {t: np.trace(v, axis1=1, axis2=2)/3 for t, v in out[name].items()}
        if residue is not None:
            out[name+'_spin_residue'] = factor*sub(residue)
    return out
