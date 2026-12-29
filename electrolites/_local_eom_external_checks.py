"""State-assignment and external-shift diagnostics shared by pair EOM paths."""
import numpy as np


def split_fock(f, q):
    """Semicanonicalize retained and discarded virtuals separately."""
    rank = q.shape[1]
    complement = np.linalg.qr(q, mode='complete')[0][:, rank:]
    eps, basis = [], []
    for u in (q, complement):
        e, x = np.linalg.eigh(u.T @ f @ u)
        eps.append(e)
        basis.append(u @ x)
    return np.concatenate(eps), np.column_stack(basis)


def root_warnings(energies, shifts, bounds, gap=1e-7):
    """Check only the computed roots. Labels in diagnostic text start at one."""
    labels = []
    adjusted = np.asarray(energies)+shifts
    for j in range(len(energies)):
        for i in range(j):
            d = energies[j]-energies[i]
            name = f'roots {i+1} and {j+1}'
            if abs(d) <= gap:
                labels.append(f'near-degenerate {name} have basis-dependent diagonal estimates')
            elif abs(d) <= bounds[i]+bounds[j]:
                labels.append(f'external shift bounds overlap for {name}')
            # Ordering has no individual meaning inside an unresolved span.
            change = adjusted[j]-adjusted[i]
            if abs(d) > gap and abs(change) > gap and change*d < 0:
                labels.append(f'estimated energies exchange the order of {name}')
    return tuple(labels)


def path_warnings(steps, matches):
    """Include unresolved assignments even when all residuals are small."""
    messages = []
    for i, step in enumerate(steps):
        if step.external is not None:
            messages.extend(f'step {i}, {x}' for x in step.external.warnings)
        if i:
            match = matches[i-1]
            for j, k in enumerate(match.order):
                if not match.accepted[j]:
                    messages.append(f'step {i}, unresolved match for previous root {j+1}')
                elif j != k:
                    messages.append(f'step {i}, previous root {j+1} now matches root {k+1}')
    return tuple(messages)
