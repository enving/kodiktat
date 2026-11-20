"""DJI-Doppeltipp ohne echtes Mikrofon und ohne Tastaturereignisse prüfen."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import unittest
from unittest.mock import Mock
from dji_button import ButtonPress, DjiButtonMonitor


def button(value, now):
    return {'event': 'button', 'value': value, 'time': now}


class DoubleTapTests(unittest.TestCase):
    def test_fragmented_and_batched_output_retains_native_event_times(self):
        import json
        monitor = Mock(enabled=True, pending=b'', detector=ButtonPress())
        # Beide Ereignispaare dürfen auch gesammelt beim Qt-Hauptthread ankommen.
        events = [button(1, 10), button(0, 10.05), button(1, 10.1), button(0, 10.15)]
        data = b'not-json\n[]\n' + b''.join(json.dumps(e).encode()+b'\n' for e in events)
        monitor.process.readAllStandardOutput.return_value = data[:17]
        DjiButtonMonitor._read(monitor)
        monitor.process.readAllStandardOutput.return_value = data[17:]
        DjiButtonMonitor._read(monitor)
        monitor.on_toggle.assert_called_once_with()
        self.assertEqual(monitor.pending, b'')

    def test_disable_prevents_queued_toggle(self):
        monitor = Mock(enabled=False, pending=b'', detector=ButtonPress())
        monitor.process.readAllStandardOutput.return_value = b'{"event":"button","value":1,"time":0}\n'
        DjiButtonMonitor._read(monitor)
        monitor.on_toggle.assert_not_called()


if __name__ == '__main__':
    unittest.main()


class ButtonPressTests(unittest.TestCase):
    def test_single_impulses_with_realistic_spacing_toggle_and_repeats_do_not(self):
        detector = ButtonPress()
        events = [(1, 10), (1, 10.001), (0, 10.006), (1, 10.1), (0, 10.11),
                  (1, 11.745), (0, 11.746)]
        self.assertEqual([detector.feed(button(v, t)) for v, t in events],
                         [True, False, False, False, False, True, False])

    def test_invalid_and_release_only_never_trigger(self):
        detector = ButtonPress()
        for event in ({}, button(0, 0), button(1, float('nan')), button(1, 'bad')):
            self.assertFalse(detector.feed(event))
