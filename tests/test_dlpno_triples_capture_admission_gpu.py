"""Exact T1 fallback under deterministic simulated capture memory pressure."""
import json

import pytest
from test_dlpno_triples_resident_gpu import test_resident_complete_sources as check_triples


@pytest.mark.parametrize('devices', [(0,), (0, 1)])
@pytest.mark.parametrize('cut', [0., .035, 2.])
@pytest.mark.parametrize('mode', ['headroom', 'construct_oom', 'copy_oom'])
def test_complete_sources_with_capture_fallback(monkeypatch, devices, cut, mode):
    import cupy as cp
    from electrolites.dlpno import cuda_graph_replay as replay
    from electrolites.dlpno.triples_resident_gpu import _Shard, ResidentTranspose, ResidentTriples
    monkeypatch.setenv('DLPNO_ADJOINT_CUDA_GRAPH', '1')
    monkeypatch.setenv('DLPNO_TRIPLES_CAPTURE_ADMISSION', '1')
    monkeypatch.setenv('DLPNO_TRIPLES_EARLY_RELEASE', '1')
    original_init, original_replay = replay.Replay.__init__, replay.Replay.__call__
    original_call, original_release = ResidentTranspose.__call__, ResidentTriples.release
    attempts, records, errors, previous = [], [], [], []
    monkeypatch.setattr(_Shard, '_capture_memory',
                        lambda self: (0 if mode == 'headroom' and self.device == 0 else 80 << 30, 80 << 30))
    def initialize(self, function, seeds, **kwargs):
        if mode == 'construct_oom' and cp.cuda.Device().id == 0:
            attempts.append(self)
            kwargs['memory_bytes'] = 512
        return original_init(self, function, seeds, **kwargs)
    def invoke(self, seeds):
        if mode == 'copy_oom' and self.device == 0 and self.statistics['calls'] == 1:
            attempts.append(self)
            raise cp.cuda.memory.OutOfMemoryError(4096, 4096, 8192)
        return original_replay(self, seeds)
    def call(operator, seeds):
        result = original_call(operator, seeds)
        gold = cp.asnumpy(result[0])
        previous.append((result[0], gold))
        for scale in (0., -.5, 1.37):
            changed = original_call(operator, [scale*seeds[0]])
            errors.append(float(cp.max(abs(changed[0]-scale*result[0]))))
        return result
    def release(plan):
        was_released = plan.released
        original_release(plan)
        if not was_released:
            records.extend(x['cuda_graph'] for x in plan.statistics['released_devices'])
    monkeypatch.setattr(replay.Replay, '__init__', initialize)
    monkeypatch.setattr(replay.Replay, '__call__', invoke)
    monkeypatch.setattr(ResidentTranspose, '__call__', call)
    monkeypatch.setattr(ResidentTriples, 'release', release)
    # CPU equations, every coefficient VJP, changed seeds, a consuming VJP,
    # and independent directional finite differences are all checked here.
    check_triples(devices, cut)
    assert max(errors) < 3e-11
    assert records[0]['mode'] == 'uncaptured' and records[0]['exact_operator']
    expected = 'insufficient_physical_headroom' if mode == 'headroom' else 'capture_allocation_failed'
    assert records[0]['reason'] == expected
    assert records[0]['calls'] == (3 if mode == 'copy_oom' else 4)
    assert all(x['released'] and x['live_bytes'] == x['reserved_bytes'] == 0 for x in records)
    if len(devices) == 2:
        assert records[1].get('mode') != 'uncaptured' and records[1]['calls'] == 4
    assert len(attempts) == (0 if mode == 'headroom' else 1)
    for attempted in attempts:
        assert attempted.released
        assert attempted.statistics['live_bytes'] == attempted.statistics['reserved_bytes'] == 0
    for output, expected in previous:
        assert float(cp.max(abs(output-cp.asarray(expected)))) < 3e-11
    print('CAPTURE_ADMISSION_REPORT '+json.dumps(dict(mode=mode,devices=devices,cut=cut,maximum_repeated_error=max(errors),attempts=len(attempts),records=records)))


@pytest.mark.parametrize('adaptive,error_kind', [(False, 'memory'), (True, 'runtime')])
def test_original_errors_are_not_hidden(monkeypatch, adaptive, error_kind):
    import cupy as cp
    from electrolites.dlpno import cuda_graph_replay as replay
    from electrolites.dlpno import reverse as ad
    from electrolites.dlpno.triples_resident_gpu import _Shard, ResidentTriples, ResidentTranspose
    from test_dlpno_triples_residual_gpu import raw_sources, state_from
    monkeypatch.setenv('DLPNO_ADJOINT_CUDA_GRAPH', '1')
    monkeypatch.setenv('DLPNO_TRIPLES_CAPTURE_ADMISSION', str(int(adaptive)))
    monkeypatch.setattr(_Shard, '_capture_memory', lambda self: (80 << 30, 80 << 30))
    raw, _ = raw_sources()
    state = state_from({name: ad.Variable(value.copy()) for name, value in raw.items()}, .035)
    from electrolites.dlpno.ref_rhf import RefDLPNO
    plan = ResidentTriples(state, (0,), workspace_bytes=1 << 20,
                          connections=RefDLPNO._triples_couplings(state))
    def fail(*args, **kwargs):
        if error_kind == 'memory':
            raise cp.cuda.memory.OutOfMemoryError(4096, 4096, 8192)
        raise RuntimeError('deliberate non-memory failure')
    monkeypatch.setattr(replay, 'Replay', fail)
    try:
        operator = ResidentTranspose(plan)
        exception = cp.cuda.memory.OutOfMemoryError if error_kind == 'memory' else RuntimeError
        with pytest.raises(exception):
            operator([cp.ones(plan.offsets[-1], dtype=cp.float64)])
        assert plan.shards[0].transpose_replay_statistics is None
        operator.release()
    finally:
        plan.release()
    assert all(x['live_bytes'] == 0 for x in plan.statistics['released_devices'])
