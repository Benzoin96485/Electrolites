"""Join background worker shutdown inside the complete gradient call.

This scope owns only pools registered by this gradient. Success, response
errors, and errors during energy-graph construction all join those pools.
Shutdown overlaps subsequent RI/orbital work; no time leaves the kernel.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import time

_current=ContextVar('dlpno_resident_gradient_scope',default=None)


def register(pool):
    scope=_current.get()
    if scope is not None and not any(x is pool for x in scope):scope.append(pool)


def owns(pool):
    scope=_current.get()
    return scope is not None and any(x is pool for x in scope)


@contextmanager
def _gradient_scope(gradient):
    pools=[];token=_current.set(pools);failure=None
    try:
        yield
    except BaseException as error:
        failure=error
        raise
    finally:
        _current.reset(token)
        begin=time.perf_counter();errors=[]
        for pool in pools:
            try:pool.close()
            except BaseException as error:errors.append(error)
        if pools:gradient._record('resident_shutdown_wait',begin)
        if errors:
            if failure is not None:
                for error in errors:failure.add_note('Resident cleanup: '+repr(error))
            else:raise errors[0]


@contextmanager
def collection_scope(gradient):
    """Bound automatic old-generation scans; explicit pressure GC stays active.

    The option affects only this process. Young-generation thresholds and
    the enabled/disabled state remain unchanged. Final collection is timed
    before returning, including on errors. Serialize opt-in scopes because
    CPython's thresholds are process-global.
    """
    import os
    if os.environ.get('DLPNO_SCOPED_GENERATION_GC','0')!='1':
        yield
        return
    import gc
    with _collection_lock:
        previous=gc.get_threshold()
        try:
            gc.set_threshold(previous[0],previous[1],max(previous[2],100))
            yield
        finally:
            begin=time.perf_counter()
            try:
                gc.collect(2)
            finally:
                gc.set_threshold(*previous)
                gradient._record('final_cyclic_collection',begin)


import threading
_collection_lock=threading.RLock()


@contextmanager
def gradient_scope(gradient):
    with collection_scope(gradient):
        with _gradient_scope(gradient):
            yield
