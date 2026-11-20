"""DJI-Doppeltipp ohne echtes Mikrofon und ohne Tastaturereignisse prüfen."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from unittest.mock import Mock
from dji_button import DoubleTap, DjiButtonMonitor


def button(value, now):
    return {'event': 'button', 'value': value, 'time': now}


class DoubleTapTests(unittest.TestCase):
    def test_two_short_taps_toggle_once_and_single_tap_does_not(self):
        d = DoubleTap()
        result = [d.feed(button(value, now)) for value, now in
                  [(1, 0), (0, .05), (1, .15), (1, .16), (0, .2), (0, .21)]]
        self.assertEqual(result, [False, False, False, False, True, False])

    def test_hold_pause_and_disconnect_do_not_toggle(self):
        cases = [
            [button(1, 0), button(0, .5), button(1, .6), button(0, .65)],
            [button(1, 0), button(0, .05), button(1, 1), button(0, 1.1)],
            [button(1, 0), button(0, .05), {'event': 'reset'}, button(1, .1), button(0, .2)],
        ]
        for events in cases:
            d = DoubleTap()
            self.assertFalse(any(d.feed(e) for e in events))

    def test_malformed_and_nonbutton_events_are_ignored(self):
        d = DoubleTap()
        for event in ({}, {'event': 'ready'}, button(1, float('nan')), button(3, 0), button(1, 'bad')):
            self.assertFalse(d.feed(event))

    def test_fragmented_and_batched_output_retains_native_event_times(self):
        import json
        monitor = Mock(enabled=True, pending=b'', detector=DoubleTap())
        # Beide Ereignispaare dürfen auch gesammelt beim Qt-Hauptthread ankommen.
        events = [button(1, 10), button(0, 10.05), button(1, 10.2), button(0, 10.25)]
        data = b'not-json\n[]\n' + b''.join(json.dumps(e).encode()+b'\n' for e in events)
        monitor.process.readAllStandardOutput.return_value = data[:17]
        DjiButtonMonitor._read(monitor)
        monitor.process.readAllStandardOutput.return_value = data[17:]
        DjiButtonMonitor._read(monitor)
        monitor.on_toggle.assert_called_once_with()
        self.assertEqual(monitor.pending, b'')

    def test_disable_prevents_queued_toggle(self):
        monitor = Mock(enabled=False, pending=b'', detector=DoubleTap())
        monitor.process.readAllStandardOutput.return_value = b'{"event":"button","value":1,"time":0}\n'
        DjiButtonMonitor._read(monitor)
        monitor.on_toggle.assert_not_called()


if __name__ == '__main__':
    unittest.main()
