"""Exercise UDP on localhost with synthetic packets; no hardware required."""

import socket
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from live_monitor import Monitor
from simulate_device import SimulatedDevice


def main():
    monitor = Monitor(source="udp", port=0)
    port = monitor.socket.getsockname()[1]
    errors = []

    def send():
        try:
            device = SimulatedDevice(drop_every=4)
            last = None
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                for _ in range(10):
                    packet = device.next_packet()
                    if packet:
                        last = packet.to_bytes()
                        sender.sendto(last, ("127.0.0.1", port))
                    time.sleep(0.01)
                sender.sendto(last, ("127.0.0.1", port))  # Deliberate duplicate.
                sender.sendto(b"invalid JSON", ("127.0.0.1", port))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=send, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            monitor.update()
            if monitor.state.invalid_packets == 1 and monitor.state.rejected_packets == 1:
                break
            time.sleep(0.01)
        thread.join(timeout=1)
        if errors:
            raise errors[0]
        assert monitor.state.received_samples == 200, monitor.state.statistics()
        assert monitor.state.missing_samples == 50, monitor.state.statistics()
        assert monitor.state.missing_packets == 2, monitor.state.statistics()
        assert monitor.state.rejected_packets == 1, monitor.state.statistics()
        assert monitor.state.invalid_packets == 1, monitor.state.statistics()
        print("UDP loopback passed:", monitor.state.statistics())
    finally:
        monitor.close()
        plt.close(monitor.figure)


if __name__ == "__main__":
    main()
