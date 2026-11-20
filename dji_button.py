"""DJI-Verbindungstaste am USB-Empfänger als optionaler Doppeltipp-Auslöser."""

import json
import logging
import math
from pathlib import Path
import shutil

from PyQt6.QtCore import QObject, QProcess

log = logging.getLogger('dictate')


class DoubleTap:
    """Nur zwei kurze, vollständig losgelassene Tastendrücke auswerten."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.down = False
        self.pressed = 0.0
        self.first_release = None
        self.last_time = None

    def feed(self, event):
        if event.get('event') == 'reset':
            self.reset()
            return False
        now, value = event.get('time'), event.get('value')
        if (event.get('event') != 'button' or type(now) not in (int, float)
                or not math.isfinite(now) or value not in (0, 1)):
            return False
        if self.last_time is not None and now < self.last_time:
            self.reset()
        self.last_time = now
        if self.first_release is not None and now - self.first_release > 0.5:
            self.first_release = None
        if value == 1 and not self.down:
            self.down, self.pressed = True, now
        elif value == 0 and self.down:
            self.down = False
            if now - self.pressed > 0.35:
                self.first_release = None
            elif self.first_release is not None:
                self.first_release = None
                return True
            else:
                self.first_release = now
        return False


class DjiButtonMonitor(QObject):
    """HID-Helfer asynchron bauen und empfangen; Qt führt den Aufruf im Hauptthread aus."""
    def __init__(self, on_toggle, state_dir, parent=None):
        super().__init__(parent)
        self.on_toggle = on_toggle
        self.source = Path(__file__).with_name('native') / 'dji_button.swift'
        self.binary = Path(state_dir) / 'dji-button-monitor'
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._error)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self.detector = DoubleTap()
        self.pending = b''
        self.phase = 'idle'
        self.enabled = False

    def configure(self, enabled):
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.detector.reset()
        if not enabled:
            if self.process.state() != QProcess.ProcessState.NotRunning:
                self.phase = 'stopping'
                self.process.terminate()
            return
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return  # Ein schneller erneuter Klick wartet auf das Ende des alten Prozesses.
        self.binary.parent.mkdir(parents=True, exist_ok=True)
        if not self.binary.exists() or self.source.stat().st_mtime > self.binary.stat().st_mtime:
            compiler = shutil.which('swiftc')
            if not compiler:
                log.error('DJI-Taste: Apple-Entwicklerwerkzeuge fehlen.')
                self.enabled = False
                return
            self.phase = 'compile'
            self.process.start(compiler, [str(self.source), '-o', str(self.binary)])
        else:
            self._listen()

    def _listen(self):
        if self.enabled:
            self.pending = b''
            self.phase = 'listen'
            self.process.start(str(self.binary), [])

    def _finished(self, code, status):
        previous, self.phase = self.phase, 'idle'
        self.detector.reset()
        if previous == 'stopping' and self.enabled:
            self.enabled = False
            self.configure(True)
        elif previous == 'compile' and code == 0 and status == QProcess.ExitStatus.NormalExit:
            self._listen()
        elif self.enabled:
            self.enabled = False
            log.error('DJI-Tastenüberwachung beendet (Code %s). In Einstellungen aus-/einschalten.', code)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.enabled = False
            log.error('DJI-Tastenüberwachung konnte nicht starten: %s', self.process.errorString())

    def _error(self):
        message = bytes(self.process.readAllStandardError()).decode(errors='replace').strip()
        if message:
            log.warning('DJI-Helfer: %s', message[-1000:])

    def _read(self):
        self.pending += bytes(self.process.readAllStandardOutput())
        while b'\n' in self.pending:
            line, self.pending = self.pending.split(b'\n', 1)
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get('event') == 'ready':
                log.info('DJI-Verbindungstaste bereit (USB-HID).')
            if self.enabled and self.detector.feed(event):
                log.info('DJI-Doppeltipp erkannt.')
                self.on_toggle()
