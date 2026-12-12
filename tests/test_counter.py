"""Unit tests for virtual counting line with hysteresis and duplicate prevention."""

from dataclasses import dataclass
from src.calibration import CountingLineConfig
from src.configuration import CounterConfig
from src.counter import LineCounter


@dataclass
class DummyTrack:
    track_id: int
    ref_point: tuple[float, float]
    age: int = 5
    class_id: int = 0
    class_name: str = "box"


def test_single_forward_crossing_counted_once():
    line = CountingLineConfig(p1=(300, 100), p2=(300, 400), direction_vector=(1, 0))
    counter = LineCounter(line, CounterConfig(min_track_age=2, hysteresis_px=10.0))

    # Move track from left (x=250) to right (x=350)
    for idx, x in enumerate([250, 280, 295, 305, 320, 350]):
        events = counter.update([DummyTrack(1, (x, 250))], timestamp_s=idx * 0.1, frame_idx=idx)
        if x == 320:
            assert len(events) == 1
            assert events[0].direction == "forward"
        else:
            assert len(events) == 0

    assert counter.total_count == 1
    assert counter.forward_count == 1


def test_hysteresis_prevents_jitter_double_count():
    line = CountingLineConfig(p1=(300, 100), p2=(300, 400), direction_vector=(1, 0))
    counter = LineCounter(line, CounterConfig(min_track_age=1, hysteresis_px=15.0))

    # Track crosses, then jitters around x=300 inside [-15, +15] dead zone
    xs = [260, 320, 305, 295, 308, 292, 330]
    for idx, x in enumerate(xs):
        counter.update([DummyTrack(7, (x, 200))], timestamp_s=idx * 0.1, frame_idx=idx)

    assert counter.total_count == 1


def test_reverse_crossing_ignored_when_unidirectional():
    line = CountingLineConfig(p1=(300, 100), p2=(300, 400), direction_vector=(1, 0))
    counter = LineCounter(line, CounterConfig(min_track_age=1, hysteresis_px=10.0, bidirectional=False))

    for idx, x in enumerate([350, 320, 280, 250]):
        counter.update([DummyTrack(3, (x, 200))], timestamp_s=idx * 0.1, frame_idx=idx)

    assert counter.total_count == 0
    assert counter.reverse_count == 0


def test_spawn_past_line_not_falsely_counted():
    line = CountingLineConfig(p1=(300, 100), p2=(300, 400), direction_vector=(1, 0))
    counter = LineCounter(line, CounterConfig(min_track_age=1, hysteresis_px=10.0))

    for idx, x in enumerate([330, 360, 390]):
        counter.update([DummyTrack(9, (x, 200))], timestamp_s=idx * 0.1, frame_idx=idx)

    assert counter.total_count == 0


def test_zone_screen_counts_entry_once():
    line = CountingLineConfig(p1=(300, 100), p2=(300, 400), direction_vector=(1, 0))
    zone = [[250.0, 150.0], [350.0, 150.0], [350.0, 350.0], [250.0, 350.0]]
    counter = LineCounter(line, CounterConfig(min_track_age=2), counting_zone_polygon=zone)

    # Track moves from outside (x=420 -> 380) into the green screen (x=300 -> 280) and exits (x=200)
    for idx, x in enumerate([420, 380, 300, 280, 200]):
        counter.update([DummyTrack(11, (x, 250))], timestamp_s=idx * 0.1, frame_idx=idx)

    assert counter.total_count == 1
    assert 11 in counter.counted_ids
