"""Recorder regressions with invented devices and samples; never opens hardware."""
import os
os.environ.setdefault("PYNPUT_BACKEND", "dummy")

import logging
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import core


def wait_for(predicate, timeout=1):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("recorder did not reach the expected state")
        threading.Event().wait(0.001)


class FakeStream:
    def __init__(self, backend, device, callback):
        self.backend, self.device, self.callback = backend, device, callback
        self.closed = False
        self.stop_calls = self.close_calls = 0

    def emit(self, value, count=320):
        data = np.full((count, 1), value, dtype=np.int16)
        self.callback(data, count, None, None)

    def start(self):
        self.backend.started.append(self.device)
        action = self.backend.actions.get(self.device)
        if isinstance(action, Exception):
            raise action
        if callable(action):
            action(self)
        elif action is not None:
            self.emit(action)

    def stop(self):
        self.stop_calls += 1
        action = self.backend.stops.get(self.device)
        if action:
            action()

    def close(self):
        self.close_calls += 1
        self.closed = True


class FakeAudio:
    def __init__(self, actions=None, count=4):
        self.actions = actions or {}
        self.stops = {}
        self.streams = []
        self.started = []
        self.opens = {}
        self.devices = [dict(name=f"Test input {i}", max_input_channels=1)
                        for i in range(count)]

    def InputStream(self, *, callback, device=None, **kwargs):
        action = self.opens.get(device)
        if action:
            action()
        stream = FakeStream(self, 0 if device is None else device, callback)
        self.streams.append(stream)
        return stream

    def query_devices(self, device=None):
        return self.devices if device is None else self.devices[device]


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeAudio({1: 1000, 2: 2000})
        self.patch = patch.object(core, "sd", self.backend)
        self.patch.start()
        # Only shorten waits; silence and signal still arrive through callbacks.
        self.timing = patch.multiple(core, FALLBACK_SILENCE_SECONDS=0.02,
                                     FALLBACK_PROBE_SECONDS=0.025,
                                     FALLBACK_POLL_SECONDS=0.002)
        self.timing.start()
        self.recorder = core.Recorder()
        self.takes = []
        self.gates = []
        self.log_handler = logging.NullHandler()
        core.log.addHandler(self.log_handler)

    def start(self):
        self.recorder.start()
        self.takes.append(self.recorder._take)

    def blocked(self):
        entered, release = threading.Event(), threading.Event()
        self.gates.append(release)

        def block():
            entered.set()
            if not release.wait(1):
                raise RuntimeError("test did not release invented driver")
        return entered, release, block

    def tearDown(self):
        for gate in self.gates:
            gate.set()
        self.recorder.detach()
        for take in self.takes:
            core.Recorder.finish(take)
            worker = getattr(take, "worker", None)
            if worker:
                worker.join(1)
                self.assertFalse(worker.is_alive())
        self.timing.stop()
        self.patch.stop()
        core.log.removeHandler(self.log_handler)

    def test_digital_silence_selects_first_signal_and_retains_samples(self):
        with self.assertLogs(core.log, level="INFO") as logs:
            self.start()
            self.backend.streams[0].emit(0)
            wait_for(lambda: self.recorder.level() == 1000)
        self.assertEqual(self.backend.started, [0, 1])
        self.assertIn("Test input 1", "\n".join(logs.output))
        audio = self.recorder.stop()
        self.assertEqual(audio.shape, (640, 1))
        self.assertTrue(np.all(audio[:320] == 0))
        self.assertTrue(np.all(audio[320:] == 1000))

    def test_no_signal_keeps_original_and_does_not_repeat_search(self):
        self.backend.actions = {1: 0, 2: 0, 3: 0}
        self.start()
        self.backend.streams[0].emit(0)
        wait_for(lambda: len(self.backend.streams) == 4
                 and self.backend.streams[-1].closed)
        self.assertFalse(self.backend.streams[0].closed)
        self.backend.streams[0].emit(0)
        self.recorder._take.worker.join(1)
        self.assertFalse(self.recorder._take.worker.is_alive())
        self.assertEqual(self.backend.started, [0, 1, 2, 3])

    def test_failing_device_is_closed_then_next_input_is_used(self):
        self.backend.actions = {1: OSError("invented unplugged device"), 2: -32768}
        self.start()
        self.backend.streams[0].emit(0)
        wait_for(lambda: self.recorder.level() == 32768)
        self.assertTrue(self.backend.streams[1].closed)
        self.assertEqual(self.backend.started, [0, 1, 2])

    def test_short_silence_quiet_signal_and_missing_callbacks_do_not_search(self):
        self.start()
        stream = self.backend.streams[0]
        # Real production boundary, without waiting three wall-clock seconds.
        with patch.object(core, "FALLBACK_SILENCE_SECONDS", 3):
            stream.emit(0, count=core.SAMPLE_RATE * 3 - 1)
            self.recorder._take.cancelled.wait(0.02)
            self.assertEqual(self.backend.started, [0])
            stream.emit(1)  # quiet, but not digital silence
        self.recorder._take.cancelled.wait(0.02)
        self.assertEqual(self.backend.started, [0])
        # No fresh callbacks must not be mistaken for all-zero audio.
        self.assertTrue(self.recorder.recording)
        self.assertEqual(self.recorder.input_name, "Test input 0")

    def test_exact_production_silence_boundary(self):
        with patch.object(core, "FALLBACK_SILENCE_SECONDS", 3):
            self.start()
            stream = self.backend.streams[0]
            stream.emit(0, count=core.SAMPLE_RATE * 3 - 1)
            self.recorder._take.cancelled.wait(0.01)
            self.assertEqual(self.backend.started, [0])
            stream.emit(0, count=1)
            wait_for(lambda: self.recorder.input_name == "Test input 1")

    def test_outputs_are_skipped_and_probe_count_is_bounded(self):
        self.backend.devices.extend(dict(name=f"Test input {i}", max_input_channels=1)
                                    for i in range(4, 14))
        self.backend.devices[1]["max_input_channels"] = 0
        self.backend.actions = {}
        self.start()
        self.backend.streams[0].emit(0)
        self.recorder._take.worker.join(1)
        self.assertFalse(self.recorder._take.worker.is_alive())
        self.assertEqual(self.backend.started, [0] + list(range(2, 2 + core.FALLBACK_MAX_INPUTS)))
        self.assertTrue(all(s.closed for s in self.backend.streams[1:]))
        self.assertFalse(self.backend.streams[0].closed)

    def test_stop_start_during_blocked_probe_cannot_adopt_old_input(self):
        entered, release, block = self.blocked()
        self.backend.opens[1] = block
        self.start()
        old = self.recorder._take
        self.backend.streams[0].emit(0)
        self.assertTrue(entered.wait(1))
        t0 = time.monotonic()
        self.assertEqual(self.recorder.level(), 0)
        self.assertIs(self.recorder.detach(), old)
        self.start()
        self.assertLess(time.monotonic() - t0, 0.1)
        current = self.recorder._take
        self.backend.streams[1].emit(2222)
        release.set()
        old.worker.join(1)
        self.assertFalse(old.worker.is_alive())
        self.assertIs(self.recorder._take, current)
        self.assertEqual(self.recorder.input_name, "Test input 0")
        self.assertEqual(self.recorder.level(), 2222)
        self.assertTrue(self.backend.streams[2].closed)
        self.assertFalse(self.backend.streams[1].closed)
        audio = core.Recorder.finish(old)
        self.assertTrue(np.all(audio == 0))

    def test_stop_during_probe_wait_closes_probe_and_keeps_trailing_audio(self):
        self.backend.actions = {}
        self.start()
        old = self.recorder._take
        stream = self.backend.streams[0]
        stream.emit(0)
        wait_for(lambda: len(self.backend.streams) == 2)
        self.recorder.detach()
        stream.emit(1234)  # GUI's existing trailing buffer, after detach
        audio = core.Recorder.finish(old)
        old.worker.join(1)
        self.assertFalse(old.worker.is_alive())
        self.assertEqual(self.backend.started, [0, 1])
        self.assertTrue(all(s.closed for s in self.backend.streams))
        self.assertTrue(np.all(audio[-320:] == 1234))
        self.assertEqual(self.recorder.level(), 0)

    def test_original_recovery_during_probe_cancels_switch(self):
        entered, release, block = self.blocked()
        self.backend.opens[1] = block
        self.start()
        self.backend.streams[0].emit(0)
        self.assertTrue(entered.wait(1))
        self.backend.streams[0].emit(777)
        release.set()
        self.recorder._take.worker.join(1)
        self.assertFalse(self.recorder._take.worker.is_alive())
        self.assertEqual(self.recorder.input_name, "Test input 0")
        self.assertEqual(self.recorder.level(), 777)
        self.assertTrue(self.backend.streams[1].closed)

    def test_slow_old_close_does_not_block_gui_or_start_or_new_level(self):
        entered, release, block = self.blocked()
        self.backend.stops[0] = block
        self.start()
        old = self.recorder._take
        self.backend.streams[0].emit(0)
        self.assertTrue(entered.wait(1))  # switched; closing original is stuck
        self.assertEqual(self.recorder.input_name, "Test input 1")
        t0 = time.monotonic()
        self.assertEqual(self.recorder.level(), 1000)
        self.recorder.detach()
        self.start()
        self.backend.streams[-1].emit(4321)
        self.assertEqual(self.recorder.level(), 4321)
        self.assertLess(time.monotonic() - t0, 0.1)
        release.set()
        old.worker.join(1)
        core.Recorder.finish(old)
        self.assertEqual(self.recorder.level(), 4321)

    def test_failed_start_and_stop_error_still_close_stream(self):
        self.backend.actions = {0: OSError("invented start failure")}
        self.backend.stops[0] = Mock(side_effect=OSError("invented stop failure"))
        with self.assertLogs(core.log, level="ERROR"):
            with self.assertRaisesRegex(OSError, "invented start failure"):
                self.recorder.start()
        self.assertFalse(self.recorder.recording)
        self.assertTrue(self.backend.streams[0].closed)
        self.backend.actions = {}
        self.start()
        self.backend.streams[-1].emit(99)
        with self.assertLogs(core.log, level="ERROR"):
            audio = self.recorder.stop()
        self.assertTrue(np.all(audio == 99))
        self.assertTrue(self.backend.streams[-1].closed)
        self.assertIsNone(core.Recorder.finish(self.takes[-1]))
        self.assertEqual(self.backend.streams[-1].close_calls, 1)

    def test_enumeration_error_and_no_other_inputs_leave_recording_active(self):
        for fail in (True, False):
            with self.subTest(enumeration_failure=fail):
                self.backend.devices = self.backend.devices[:1]
                self.start()
                with patch.object(self.backend, "query_devices",
                                  side_effect=OSError("invented enumeration failure")) if fail else patch.object(
                                      self.backend, "query_devices", wraps=self.backend.query_devices):
                    with self.assertLogs(core.log, level="WARNING") as logs:
                        self.backend.streams[-1].emit(0)
                        self.recorder._take.worker.join(1)
                    self.assertFalse(self.recorder._take.worker.is_alive())
                    self.assertTrue(any("Mikrofon-Fallback" in line for line in logs.output))
                    self.assertTrue(self.recorder.recording)
                    self.assertFalse(self.backend.streams[-1].closed)
                self.recorder.stop()

    def test_gui_warning_uses_active_input_without_device_query(self):
        import gui
        self.start()
        self.backend.streams[0].emit(0)
        wait_for(lambda: self.recorder.input_name == "Test input 1")
        # Let the displayed peak expire to exercise GUI's warning path.
        with self.recorder._take.lock:
            self.recorder._take.source.peaks.clear()
        window = Mock(recording_active=True, recorder=self.recorder,
                      _silent_secs=3.0, _warned_nosignal=False, _rec_start=0)
        with patch.object(self.backend, "query_devices", side_effect=AssertionError("GUI did device IO")), \
                self.assertLogs(core.log, level="WARNING") as logs:
            gui.MainWindow._update_level(window)
        self.assertIn("Test input 1", "\n".join(logs.output))
        window._badge.update.assert_called_once_with(0, True)

    def test_only_one_device_search_across_overlapping_takes(self):
        entered, release, block = self.blocked()
        self.backend.opens[1] = block
        self.start()
        old = self.recorder._take
        self.backend.streams[0].emit(0)
        self.assertTrue(entered.wait(1))
        self.recorder.detach()
        self.start()
        current = self.recorder._take
        self.backend.streams[1].emit(0)
        current.cancelled.wait(0.02)
        # New default stream may start; a second probe must wait for the old one.
        self.assertEqual(len(self.backend.streams), 2)
        self.backend.opens.clear()
        release.set()
        wait_for(lambda: self.recorder.input_name == "Test input 1")
        old.worker.join(1)
        current.worker.join(1)
        self.assertFalse(old.worker.is_alive())
        self.assertFalse(current.worker.is_alive())
        probes = [s for s in self.backend.streams if s.device == 1]
        self.assertEqual(len(probes), 2)
        self.assertTrue(probes[0].closed)
        self.assertFalse(probes[1].closed)

    def test_callbacks_and_level_polling_during_stop_start_keep_takes_separate(self):
        self.start()
        old = self.recorder._take
        original = self.backend.streams[0]
        entered, release, block = self.blocked()
        self.backend.opens[1] = block
        original.emit(0)
        self.assertTrue(entered.wait(1))
        done = threading.Event()
        errors = []

        def callbacks():
            try:
                for _ in range(1000):
                    original.emit(111, count=16)
                    self.recorder.level()
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=callbacks)
        worker.start()
        self.recorder.detach()
        self.start()
        current = self.backend.streams[1]
        for _ in range(100):
            current.emit(222, count=16)
            self.assertIn(self.recorder.level(), (0, 222))
        old_audio = core.Recorder.finish(old)
        release.set()
        self.assertTrue(done.wait(1))
        worker.join(1)
        self.assertEqual(errors, [])
        new_audio = self.recorder.stop()
        self.assertTrue(np.all(new_audio == 222))
        self.assertFalse(np.any(old_audio == 222))

    def test_stop_during_initial_open_does_not_leak_or_replace_next_take(self):
        entered, release, block = self.blocked()
        self.backend.opens[None] = block
        errors = []

        def start():
            try:
                self.recorder.start()
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=start)
        worker.start()
        self.assertTrue(entered.wait(1))
        old = self.recorder.detach()
        self.takes.append(old)
        self.assertIsNone(core.Recorder.finish(old))
        self.backend.opens.clear()
        self.start()
        current = self.recorder._take
        release.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertIs(self.recorder._take, current)
        self.assertTrue(self.backend.streams[1].closed)
        self.assertFalse(self.backend.streams[0].closed)

    def test_below_threshold_probe_and_constructor_error_are_skipped(self):
        self.backend.actions = {1: core.SIGNAL_PEAK - 1, 3: core.SIGNAL_PEAK}
        self.backend.opens[2] = Mock(side_effect=OSError("invented constructor failure"))
        self.start()
        with self.assertLogs(core.log, level="INFO") as logs:
            self.backend.streams[0].emit(0)
            wait_for(lambda: self.recorder.input_name == "Test input 3")
        self.assertEqual(self.backend.started, [0, 1, 3])
        self.assertTrue(self.backend.streams[1].closed)
        self.assertIn("nicht nutzbar", "\n".join(logs.output))

    def test_finish_retains_callbacks_delivered_by_stop(self):
        self.start()
        stream = self.backend.streams[0]
        stream.emit(123)
        self.backend.stops[0] = lambda: stream.emit(456)
        audio = self.recorder.stop()
        self.assertEqual(audio.shape, (640, 1))
        self.assertTrue(np.all(audio[:320] == 123))
        self.assertTrue(np.all(audio[320:] == 456))
        stream.emit(789)  # A late callback after close cannot change the take.
        self.assertEqual(len(self.takes[-1].frames), 2)


if __name__ == "__main__":
    unittest.main()
