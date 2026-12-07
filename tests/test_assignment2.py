from tests.test_responder_allocator import resp, inc, StubPlanner, pairs
from src.responder_allocator import allocate
from src.duty import on_duty
from src.simulation import run_simulation
from tests.test_simulation import resp as initial, data
from src.statistics import compute_statistics


def test_team_waits_for_last_arrival():
    incident = inc('I', 'B', cap='Medical;Fire')
    result = allocate([incident], [resp('R1','A'), resp('R2','C', ('Fire',))], StubPlanner({('A','B'): 5, ('C','B'): 15}), 0)
    assert pairs(result) == {('R1','I'), ('R2','I')}
    assert {a.busy_until for a in result.assignments} == {25}
    stats = compute_statistics([incident], result if hasattr(result,'unhandled') else __import__('types').SimpleNamespace(assignments=result.assignments, unhandled=[]))
    assert stats.incidents_handled == 1 and stats.average_response_time == 15


def test_shift_gap_and_restart():
    r = initial('R1','A'); r['shifts'] = [(0,10),(30,100)]
    assert on_duty(r,0) and not on_duty(r,10) and on_duty(r,30)
    result = run_simulation(data([r],[inc('I','A',ts=15)]), StubPlanner({}))
    assert result.assignments[0].start_time == 30


def test_no_partial_team_or_shift_overrun():
    r = resp('R1','A'); r['shifts'] = [(0, 5)]
    assert not allocate([inc('I','A')],[r],StubPlanner({}),0).assignments
    assert not allocate([inc('I','A',cap='Medical;Fire')],[r],StubPlanner({}),0).assignments
