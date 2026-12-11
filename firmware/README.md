# ESP32 protocol groundwork

`ecg_udp_simulator/` is a synthetic Wi-Fi sender sketch for the Arduino ESP32
framework. It has not been compiled or tested on a board in this workspace.
It reads no ADC pins and does not implement AD8232 acquisition. It uses only
WiFi/WiFiUDP plus ESP32 system APIs; no external JSON library is required.

When the board is available, open `ecg_udp_simulator.ino` in the Arduino IDE,
select the actual ESP32 board and its port, copy `config.example.h` to `config.h`,
and enter local network credentials and the laptop's LAN IPv4 address. Keep
config.h private. Compile before uploading. Board selection and actual core
compatibility still need verification; no board-specific ADC pins are assumed.

On the laptop, use the project environment and run:

    python live_monitor.py --source udp --bind 0.0.0.0 --reconnect-after 3 --record

Bind 0.0.0.0 allows packets from network interfaces; use this only on a trusted
local network. UDP v1 has no authentication or encryption. A new session is
accepted automatically only after the accepted-data timeout; otherwise use
Reset stream. A board resuming too soon after restart may need to wait until
the timeout or have the monitor manually reset. Host firewall/network isolation
can prevent delivery. Localhost simulation does not test these conditions.

The sketch produces 25 samples per packet at nominal 250 Hz, units a.u., and
lead_off=null. Sequence and first_sample increase even when sending fails.
Scheduling overruns and Wi-Fi reconnects start a new session rather than
pretending continuous acquisition. This simple loop is protocol groundwork,
not a hardware-timed sampling implementation. Validate scheduling under load
before using it as a timing reference.

Actual acquisition still needs board-specific ADC/input setup, hardware-timed
sampling with a bounded queue, explicit overflow handling, calibration, real
lead-off wiring, and measured timing. Do not relabel ADC counts as mV without
calibration. No classifier runs on the board or in the live monitor.

This synthetic firmware test needs no human connection. Human-connected work
requires appropriate supervision and battery-powered wireless operation with
no USB, charging, or mains instrument connections. The prototype is educational,
not a clinical diagnostic device.
