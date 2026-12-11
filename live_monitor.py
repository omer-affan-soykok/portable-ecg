"""Laptop waveform monitor. Default source is a synthetic 250 Hz simulation."""

import argparse
import math
from pathlib import Path
import socket
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import numpy as np

from live_stream import StreamState, SessionRecorder, parse_packet
from simulate_device import SimulatedDevice
from streaming_beats import StreamingBeatTracker


class Monitor:
    def __init__(self, source="simulation", bind="127.0.0.1", port=8765, drop_every=0, reconnect_after=None):
        if reconnect_after is not None and (source != "udp" or not math.isfinite(reconnect_after) or reconnect_after < 2):
            raise ValueError("Automatic reconnect requires UDP and a timeout of at least 2 seconds.")
        self.reconnect_after = reconnect_after
        self.retired_sessions = set()
        self.source = source
        self.state = StreamState()
        self.tracker = StreamingBeatTracker()
        self.device = SimulatedDevice(drop_every)
        self.socket = None
        if source == "udp":
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                self.socket.bind((bind, port))
                self.socket.setblocking(False)
            except OSError:
                self.socket.close()
                raise
        self.started = time.monotonic()
        self.next_due = self.started
        self.recorder = None
        self.paused = False
        self.closed = False
        self.stale_after_seconds = 2
        self.last_message = ""
        self.figure, self.axis = plt.subplots(figsize=(13, 6))
        self.figure.subplots_adjust(bottom=0.25, top=0.75)
        self.line, = self.axis.plot([], [], linewidth=0.9)
        self.beat_markers, = self.axis.plot([], [], "x", color="darkorange", markersize=6,
                                           label="Experimental beat candidates")
        self.axis.legend(loc="upper right", fontsize=8)
        self.axis.set(xlabel="Sender sample-index time (seconds)", ylabel="Amplitude (source units)",
                      title="Live waveform — synthetic simulation" if source == "simulation"
                      else f"UDP waveform — listening on {bind}:{port}" if source == "udp"
                      else "Recorded waveform replay")
        self.axis.grid(alpha=0.3)
        self.status = self.figure.text(0.08, 0.89, "Waiting for packets...", fontsize=10)
        self.rate_text = self.figure.text(0.08, 0.81, "Experimental rate: — bpm", fontsize=11)
        self.note = self.figure.text(0.08, 0.04,
                                     "Educational display. No live diagnosis. Simulation uses arbitrary units.", fontsize=9)
        self.record_button = Button(self.figure.add_axes([0.10, 0.12, 0.19, 0.06]), "Start recording")
        self.pause_button = Button(self.figure.add_axes([0.39, 0.12, 0.16, 0.06]), "Pause plot")
        self.reset_button = Button(self.figure.add_axes([0.67, 0.12, 0.20, 0.06]), "Reset stream")
        self.record_button.on_clicked(self.toggle_recording)
        self.pause_button.on_clicked(self.toggle_pause)
        self.reset_button.on_clicked(self.reset)
        self.figure.canvas.mpl_connect("close_event", self.close)
        self.animation = None

    def toggle_recording(self, event=None):
        if self.recorder:
            self.recorder.close(self.state.statistics())
            self.last_message = f"Saved: {self.recorder.folder}"
            print(self.last_message)
            self.recorder = None
            self.record_button.label.set_text("Start recording")
        else:
            root = Path(__file__).resolve().parent / "results/live_sessions"
            self.recorder = SessionRecorder(root, self.source)
            self.last_message = f"Recording: {self.recorder.folder.name}"
            self.record_button.label.set_text("Stop recording")

    def toggle_pause(self, event=None):
        self.paused = not self.paused
        self.pause_button.label.set_text("Resume plot" if self.paused else "Pause plot")

    def reset(self, event=None):
        if self.recorder:
            self.toggle_recording()
        self.state = StreamState()
        self.retired_sessions.clear()
        self.tracker.reset()
        self.line.set_data([], [])
        self.beat_markers.set_data([], [])
        self.last_message = "Stream reset; next valid session will be accepted."
        if self.source == "simulation":
            self.device = SimulatedDevice(self.device.drop_every)
            self.next_due = time.monotonic()
        elif self.socket:
            # Discard already-buffered datagrams before accepting a new session.
            for _ in range(1000):
                try:
                    self.socket.recvfrom(16001)
                except BlockingIOError:
                    break

    def poll(self, now):
        packets = []
        if self.source == "simulation":
            for _ in range(20):
                if now < self.next_due:
                    break
                packet = self.device.next_packet()
                self.next_due += 0.1
                if packet:
                    packets.append(packet.to_bytes())
        else:
            for _ in range(200):
                try:
                    raw, _ = self.socket.recvfrom(16001)
                except BlockingIOError:
                    break
                packets.append(raw)
        for raw in packets:
            try:
                packet = parse_packet(raw)
            except ValueError as error:
                self.state.invalid_packets += 1
                self.last_message = str(error)
                continue
            self.accept_packet(packet, now)

    def accept_packet(self, packet, now):
        state = self.state
        foreign = state.session_id is not None and packet.session_id != state.session_id
        if packet.session_id in self.retired_sessions:
            state.rejected_packets += 1
            self.last_message = "Rejected packet from a retired sender session."
            return False
        if (foreign and self.reconnect_after is not None and state.last_received is not None
                and now - state.last_received >= self.reconnect_after and len(self.retired_sessions) < 128):
            previous = state.session_id
            recording = self.recorder is not None
            if recording:
                self.toggle_recording()
            self.retired_sessions.add(previous)
            self.state = StreamState()
            self.tracker.reset()
            self.line.set_data([], [])
            self.beat_markers.set_data([], [])
            if recording:
                self.toggle_recording()
                self.recorder.metadata["reconnect"] = {
                    "previous_session_id": previous, "reason": "New sender session after accepted-data timeout",
                    "timeout_seconds": self.reconnect_after}
                self.recorder._save_metadata()
            self.last_message = f"Reconnected: {previous} → {packet.session_id}; counters restarted."
        # A prolonged host-time interruption invalidates rhythm history even if
        # sample indices resume contiguously; do this before processing recovery.
        if (self.state.last_received is not None
                and now - self.state.last_received > self.stale_after_seconds):
            self.tracker.reset()
        if not self.state.accept(packet, now):
            self.last_message = "Rejected duplicate, out-of-order or changed-session/config packet. Reset stream to choose another sender."
            return False
        self.tracker.process(packet)
        if self.recorder:
            self.recorder.write(packet, now)
        return True

    def update(self, frame=None):
        if self.closed:
            return
        now = time.monotonic()
        self.poll(now)
        state = self.state
        if state.times and not self.paused:
            times = np.array(state.times)
            values = np.array(state.values)
            self.line.set_data(times, values)
            right = max(10, times[-1])
            self.axis.set_xlim(max(0, right - 10), right)
            finite = values[np.isfinite(values)]
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
                margin = max((high - low) * 0.15, 0.1)
                self.axis.set_ylim(low - margin, high + margin)
            self.axis.set_ylabel(f"Amplitude ({state.units})")
            visible = [(sample / state.sample_rate_hz, amplitude)
                       for sample, amplitude in self.tracker.beats
                       if sample / state.sample_rate_hz >= max(0, right - 10)]
            self.beat_markers.set_data([point[0] for point in visible], [point[1] for point in visible])
        age = now - state.last_received if state.last_received is not None else None
        delivery = "WAITING" if age is None else "STALE" if age > self.stale_after_seconds else "RECEIVING"
        if delivery == "STALE":
            self.tracker.reset()
        bpm, reason = self.tracker.estimate()
        if delivery != "RECEIVING":
            bpm, reason = None, "no current data"
        rate = "—" if bpm is None else f"{bpm:.1f}"
        self.rate_text.set_text(f"Experimental rate: {rate} bpm | {reason} | UNVALIDATED")
        lead = "LEAD OFF (waveform hidden)" if state.lead_off else "lead state unspecified" if state.lead_off is None else "sender reports leads attached"
        self.status.set_text(
            f"{delivery} | {self.source} | nominal {state.sample_rate_hz or '—'} Hz | {lead}\n"
            f"Received {state.received_samples} samples / {state.received_packets} packets | "
            f"missing {state.missing_samples} samples / {state.missing_packets} packets | "
            f"rejected {state.rejected_packets}, invalid {state.invalid_packets}"
        )
        if self.last_message:
            self.note.set_text(self.last_message)
        return self.line, self.beat_markers,

    def run(self):
        self.animation = FuncAnimation(self.figure, self.update, interval=50, cache_frame_data=False)
        try:
            plt.show()
        finally:
            self.close()

    def close(self, event=None):
        if self.closed:
            return
        if self.recorder:
            self.recorder.close(self.state.statistics())
            print("Recording saved:", self.recorder.folder)
        if self.socket:
            self.socket.close()
        self.closed = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["simulation", "udp"], default="simulation")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--drop-every", type=int, default=0)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--headless-seconds", type=float, default=0,
                        help="Run without GUI for this duration, record and save a PNG.")
    parser.add_argument("--reconnect-after", type=float, default=None,
                        help="UDP only: accept a new session after this many seconds without accepted data (minimum 2).")
    args = parser.parse_args()
    if (args.drop_every < 0 or not math.isfinite(args.headless_seconds)
            or args.headless_seconds < 0 or not 1 <= args.port <= 65535):
        parser.error("Invalid loss interval, duration or port.")
    if args.reconnect_after is not None and (args.source != "udp" or not math.isfinite(args.reconnect_after) or args.reconnect_after < 2):
        parser.error("--reconnect-after requires UDP and a finite timeout of at least 2 seconds.")
    monitor = Monitor(args.source, args.bind, args.port, args.drop_every, args.reconnect_after)
    if args.record or args.headless_seconds:
        monitor.toggle_recording()
    if args.headless_seconds:
        try:
            end = time.monotonic() + args.headless_seconds
            while time.monotonic() < end:
                monitor.update()
                time.sleep(0.02)
            monitor.figure.savefig(monitor.recorder.folder / "waveform.png", dpi=150)
        finally:
            monitor.close()
            plt.close(monitor.figure)
    else:
        monitor.run()


if __name__ == "__main__":
    main()
