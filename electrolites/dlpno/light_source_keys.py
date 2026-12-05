import numpy as np

def _key_token(key):
    if not isinstance(key, tuple):
        key = (key,)
    tokens = []
    for index in key:
        if isinstance(index, slice):
            tokens.append(('slice', index.start, index.stop, index.step))
        else:
            array = np.asarray(index)
            tokens.append((array.dtype.str, array.shape, array.tobytes()))
    return tuple(tokens)
