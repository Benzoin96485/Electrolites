"""Selected-space optical coupling for simplified response."""
import numpy as np


def build(mf, xp, limit, optical, *, gradients, pairs, spin_factor, block):
    """Use the static cavity and separate ground and transition dielectrics."""
    from . import _tda_cpcm

    if xp is np:
        from pyscf.solvent.pcm import PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM
    pcm = mf.with_solvent
    if pcm.method.upper() == 'COSMO':
        # stda._solvent has checked geometry, SCF provenance, frozen flag
        # and the different (epsilon-1)/(epsilon+1/2) prefactor. COSMO
        # shares the conductor matrix and integral derivatives with C-PCM.
        method = pcm.surface_discretization_method.upper()
        if (type(pcm) is not PCM or method not in ('SWIG', 'ISWIG')
                or getattr(pcm, 'lowmem_intermediate_storage', False)):
            raise NotImplementedError('requires standard COSMO with a stored SWIG or ISWIG surface')
        if ('R_sw_J' in pcm.surface) != (method == 'SWIG'):
            raise ValueError('stale COSMO surface')
        scale = float(pcm._intermediates['f_epsilon'])
    else:
        scale = _tda_cpcm._check(pcm, mf.mol, PCM)
    factor = 0.
    if optical is not None:
        half = .5 if pcm.method.upper() == 'COSMO' else 0.
        factor = 1. if np.isinf(optical) else (optical-1)/(optical+half)
    field = _tda_cpcm.Field(pcm, scale, factor, spin_factor != 0.)
    n = mf.mol.nao
    work = field.workspace(False, fixed=not gradients)
    if pairs:
        tile = min(block, pairs)*min(block, field.size)*n
        work += 8.e-6*(3*field.size*pairs+2*pairs*pairs+n*n+tile)
    if work > limit:
        raise MemoryError('estimated surface workspace exceeds max_memory')
    if xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    field.build()
    field.check_ground(mf)
    return field


def kernel(field, ints, index):
    """Transition potential of each retained pair on the existing cavity."""
    xp = field.xp
    b = field.b
    pairs = xp.empty((sum(len(i) for i, _ in index), field.size))
    offset = 0
    for ch, (i, a) in zip(ints.channels, index):
        for start in range(0, len(i), ints.block):
            sl = slice(start, start+ints.block)
            u = ch.ci[:, i[sl]]
            v = ch.ca[:, a[sl]]
            # Avoid the temporary tensor (number of pairs, AO, surface).
            for g in range(0, field.size, ints.block):
                grid = slice(g, g+ints.block)
                block = b[:, :, grid].transpose(2, 0, 1)
                pairs[offset:offset+u.shape[1], grid] = xp.einsum('gib,ib->bg', block @ v, u)
            offset += u.shape[1]
    value = -ints.s*field.transition*(pairs @ field.solve(pairs).T)
    if not bool(xp.isfinite(value).all()):
        raise ValueError('nonfinite optical reaction field')
    return (value+value.T)*.5


def source(field, ints, index, amplitude):
    """Return the transition density for Field.first and d omega/d C.

    A and B receive the same coupling, so the derivative depends only on
    X+Y. Field.first uses -2 times the transition screening factor in
    its quadratic form. The unrestricted spin sum therefore needs 1/√2.
    """
    xp = field.xp
    p = xp.zeros((field.mol.nao,)*2)
    blocks = []
    offset = 0
    for ch, (i, a) in zip(ints.channels, index):
        z = xp.zeros_like(ch.gap)
        z[i, a] = amplitude[offset:offset+len(i)]
        offset += len(i)
        p += ch.ci @ z @ ch.ca.T
        blocks.append(z)
    p = .5*(p+p.T)
    reaction = 2*ints.s*field.response(p, transition=True)
    bars = [reaction @ xp.hstack((ch.ca @ z.T, ch.ci @ z))
            for ch, z in zip(ints.channels, blocks)]
    return np.sqrt(ints.s/2)*p, bars
