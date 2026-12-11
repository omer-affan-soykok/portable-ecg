# Acquisition/display software before hardware

This is the laptop-side acquisition/display path. It is separate from the
MIT-BIH offline ML scripts and does not load their classifiers or perform
live diagnosis. It now includes an explicitly unvalidated streaming peak/rate
estimate. The default source is a synthetic signal sampled directly
at 250 Hz; it is not MIT-BIH data relabeled as 250 Hz.

## Start with one click

Open `live_monitor.py` in VS Code and choose **Run Python → Run Python File in
Terminal**. A synthetic waveform scrolls through a ten-second display.

- **Start recording** creates a new uniquely named session folder.
- **Stop recording** closes its files and writes final metadata.
- **Pause plot** freezes only the drawing; acquisition and recording continue.
- **Reset stream** closes any active recording, clears counters/display, and
  accepts the next session. The simulator restarts from a new session ID.
- Close the graph window to stop and finish any active recording.

The simulated waveform is a simple illustrative pulse combination in arbitrary
units (`a.u.`). It is not a physiological model, hardware measurement or test
of arrhythmia recognition. The status shows nominal sampling rate, delivery,
lead-state field and loss/rejection counters. A stream without accepted data
for two seconds is labeled STALE; that is a transport status, not a patient alert.

## Recording and replay

Each session under `results/live_sessions/` contains:

- `samples.csv`: original values, source units, session/sequence/sample indices,
  nominal device time, lead flag and host monotonic arrival time.
- `packets.jsonl`: accepted validated packets with original sample values.
- `metadata.json`: source, protocol version, recording counts, close status and
  cumulative monitor counters at recording stop.

The CSV contains received values only; missing samples are not fabricated.
The display inserts NaN breaks across missing data. If a sender reports
`lead_off=true`, its waveform is hidden, but raw values and the flag remain
in the recording. A missing lead flag means unspecified, not verified attachment.

Monitor counters can include data received before recording started; the
separate `recorded_samples`/`recorded_packets` fields describe the actual file.
Only accepted packets are stored, so replay reproduces sample positions and
observable gaps rather than malformed or rejected datagram traffic. A forcibly
terminated process may leave metadata marked `recording`; flushed raw files
may still be usable but a clean close has not been verified.

Run `replay_session.py` through the VS Code menu to replay the newest session.
The title identifies its original source. Playback follows the sender sample
clock, not original host network-arrival jitter. To choose a session or speed:

```sh
.venv/bin/python replay_session.py results/live_sessions/SESSION_FOLDER --speed 2
```

Replay is limited to 50 MB of packet data per interactive session. Reset
restarts replay. Recording a replay creates a new session labeled `replay`.

After stopping a recording, run `review_live_session.py` through the same
VS Code menu to review the newest session. It checks every packet against
its CSV sample rows, validates recording counts and arrival-time ordering,
and saves `review.json` with observed gaps, lead-off counts and file hashes.
It reads the files in a streaming fashion rather than loading all CSV rows.

To choose a session explicitly:

```sh
.venv/bin/python review_live_session.py results/live_sessions/SESSION_FOLDER
```

An inconsistent file fails the check; the script does not repair or overwrite
raw logs. An unclean close is reported explicitly even when packet/CSV contents
agree. These checks assess file integrity and delivery, not physiological
signal quality, calibration or actual ADC clock accuracy. Missing samples
before the recording starts or after its last packet cannot be inferred.

## UDP test on this laptop

In one terminal, run:

```sh
.venv/bin/python live_monitor.py --source udp
```

In a second terminal, run:

```sh
.venv/bin/python simulate_device.py --duration 30 --drop-every 10
```

The sender targets `127.0.0.1:8765` by default, so both processes stay on this
laptop. Every tenth packet is deliberately omitted in this example. Gaps
become observable when a subsequent packet arrives; a final dropped packet
cannot be inferred from silence alone.

Run `check_live_transport.py` for an automatic localhost UDP check. It sends
eight valid packets, skips two, then sends a duplicate and invalid JSON. The
expected counts are 200 received samples, 50 missing samples, two missing
packets, one rejection and one invalid packet.

The receiver locks onto the first valid session/rate/units. Different sessions,
rate or unit changes, overlaps and older sequence numbers are rejected until
Reset stream. It does not reorder or retransmit UDP packets. Joining an
already-running stream starts at its current index and does not count data
sent before joining as loss. The ten-second buffer is bounded.

## Future ESP32 packet contract (version 1)

One UTF-8 JSON object per UDP datagram:

```json
{
  "version": 1,
  "session_id": "boot_123abc",
  "sequence": 0,
  "first_sample": 0,
  "sample_rate_hz": 250,
  "units": "adc_counts",
  "samples": [2040, 2051, 2060],
  "lead_off": null
}
```

The short three-sample list is only a format example. The simulator batches
25 samples at 250 Hz, sending ten packets per second (up to 100 ms of batching
delay, plus network and drawing delays).

| Field | Contract |
| --- | --- |
| `version` | Integer 1 |
| `session_id` | New ID per boot/acquisition restart; 1–64 letters, digits, `_` or `-` |
| `sequence` | Nonnegative increasing integer packet sequence |
| `first_sample` | Index of the first value since the acquisition session started |
| `sample_rate_hz` | Nominal integer sampling rate; receiver accepts 100–1000 Hz |
| `units` | `adc_counts`, `mV`, or `a.u.`; no implicit conversion |
| `samples` | 1–250 finite numeric values; maximum datagram size 16,000 bytes |
| `lead_off` | Boolean if available, otherwise null/omitted |

Integer indices must remain within 2^53 and a packet may not cross that bound.
ADC counts must remain counts until a justified calibration establishes the
conversion to physical voltage. The monitor trusts the declared unit but does
not establish calibration. Sender timestamps are derived from sample indices
and nominal rate; packet arrival does not prove actual ADC timing accuracy.
Sampling and packet transmission must eventually be separate firmware tasks.

For a future device on the same controlled lab LAN, the explicit receiver
command is `live_monitor.py --source udp --bind 0.0.0.0 --port 8765`; the sender
would target the laptop's LAN IP. This is a simple unencrypted prototype
transport. It has not been tested with ESP32 firmware or human-connected hardware.

No firmware, wiring, calibration or human testing is implemented here. Keep
future human-connected testing supervised, battery-powered and wireless,
without USB, charging or mains-connected instruments.

## Verification

The non-network unit tests cover packet validation, gaps, session locking,
lead-off masking, bounded buffers, logging, pause behavior and replay. Run:

```sh
.venv/bin/python -m unittest discover -v
```

For a brief simulated recording and PNG without opening a graph window:

```sh
MPLBACKEND=Agg .venv/bin/python live_monitor.py --headless-seconds 3 --drop-every 4
```

No new package dependencies were added for this stage.

## Experimental streaming beats and rate

`live_monitor.py` and replay now show orange candidate markers and an
**Experimental rate … UNVALIDATED** label. No new command is needed.
The rate is calculated from detected intervals, not from reference annotations
or the simulator's declared pulse frequency. It is not arrhythmia classification.

The separate `StreamingBeatTracker` uses only samples received so far:

1. Causal exponential smoothing (8 ms time constant) and a slowly updated
   baseline (600 ms time constant).
2. Absolute baseline-corrected amplitude, responding to either polarity.
3. Two-second warmup/history; a heuristic threshold of 0.60 × the preceding
   history's 99th percentile, refreshed every ten samples.
4. A local maximum confirmed with one following sample and 250 ms minimum
   candidate separation.
5. After at least three detected intervals, rate = 60 divided by the median
   of up to the latest five intervals.

The detector history includes the most recently received confirming sample.
There is no full-segment sort or future-window access. Packet batching still
adds latency. The ten-sample threshold refresh remains sample-based rather than
dependent on packet boundaries.

The two-second warmup, threshold fraction, separation and three-second pause
policy are engineering exercise choices, not validated physiological limits.
The detector may confuse noise or other waveform components with beats, miss
beats, or fail at rates/shapes not represented by the synthetic example.

On discontinuities, lead-off flags, or a stream reset, interval history is
cleared and fresh warmup/intervals are required. A three-second absence of
candidates makes the rate unavailable. Host transport staleness also hides
and resets the estimate. Slow replay scales its transport timeout so deliberate
slow playback is not mistaken for network loss. A missing lead-state flag
does not establish good electrode contact or signal quality.

Raw recording files remain raw; displayed rate estimates are not written as
clinical measurements. Replay recalculates estimates from the start of its
recording, so its initial warmup may differ from a monitor that was already
running when recording began. No old rate is bridged across a recorded gap.

Run `evaluate_streaming_beats.py` for a faster-than-real-time causal feed of
native 360 Hz data from already-observed development records 100, 105 and 108.
This does not relabel 360 Hz recordings as 250 Hz or resample them. Reference
annotations are used only afterward for the existing 50 ms detection match.
Warmup beats remain included in the score; no boundary beats are silently removed.

| Record | TP | FP | FN | Beat-detection F1 |
| --- | ---: | ---: | ---: | ---: |
| 100 | 2269 | 1 | 4 | 0.999 |
| 105 | 2435 | 170 | 137 | 0.941 |
| 108 | 1396 | 477 | 367 | 0.768 |

Reports, unmatched events, parameters and a comparison plot are saved under
`results/streaming_beats/`. These are development detection results, not
validation of live rate accuracy, clinical performance or hardware behavior.
Reserved test recordings remain untouched.

`test_streaming_beats.py` checks known synthetic frequency at 250/360 Hz,
packet-boundary invariance, inverted polarity, flat input, gaps, lead-off,
long quiet periods and hiding the estimate after host staleness.

## Recorded ECG simulation at 250 Hz

Open `recorded_monitor.py`, then right-click → **Run Python → Run Python File in
Terminal**. It plays 30 seconds of local MIT-BIH record 100 in mV, converted from
360 Hz to 250 Hz. The existing live display, experimental causal tracker,
recording buttons and reset controls work with this source. Reset starts the
excerpt again with a new session identifier. When playback ends, the display
becomes stale; it does not silently loop.

This is recorded dataset simulation, not incoming hardware data. Conversion is
offline and uses future source samples. Packet sample indices start at zero for
the excerpt; metadata retains the original record offset. Annotations and
classifier models are not used by this source.

Optional terminal commands, from the project folder:

```sh
.venv/bin/python recorded_monitor.py --record 105 --start 600 --duration 30
.venv/bin/python recorded_monitor.py --drop-every 7 --lead-off-every 5
.venv/bin/python recorded_monitor.py --duration 10 --save-preview
```

`--save-preview` processes without wall-clock pacing and records a PNG and a
session for integrity review. Its host arrival times are simulated playback
times; do not interpret them as network timing measurements. Both dropped
packets and lead-off flags are simulated faults. Lead-off hides samples on the
plot and resets tracking while retaining received raw values in recordings.
The source is finite, sends any partial final packet, and cannot expose trailing
loss to the receiver without a later packet. Source choices are restricted to
the configured training and validation records; reserved tests are blocked
before waveform access. Missing local records must be prepared separately.

For a real localhost UDP path, open two VS Code terminals. In the first run:

```sh
.venv/bin/python live_monitor.py --source udp --record
```

In the second run:

```sh
.venv/bin/python recorded_device.py --duration 30
```

The sender prints original-record provenance and hashes. Generic UDP receiver
recordings identify the packet session but do not automatically receive this
out-of-band provenance; save the sender output when using this two-terminal
mode. `recorded_monitor.py` embeds provenance directly in session metadata.

`check_recorded_transport.py` runs an automated ephemeral-port localhost check:
recorded mV waveform, packet drops, lead-off flags, a duplicate, malformed JSON,
a partial last packet, exact recorded-value comparison, and CSV/JSONL integrity
review. It records its source provenance with the session. This validates a
software path; it does not simulate ADC quantization, analog filtering, clock
drift, actual lead-off circuitry or hardware safety. The ML classifier remains
separate from live monitoring.

Completed integration check: 578 transmitted samples were recorded exactly,
175 deliberately missing samples were counted, and one duplicate plus one
malformed datagram were rejected. The recorded-source preview also passed
integrity review with 2,150 received samples, 350 missing samples and 450 samples
flagged as simulated lead-off. These checks exercised local software only.

## Connection recovery and sender restarts

The default remains manual: use **Reset stream** after a sender changes session.
A rejection now explains that duplicates, reordering or session/config changes
were rejected and points to reset. Optional automatic recovery is available:

```sh
.venv/bin/python live_monitor.py --source udp --reconnect-after 3 --record
```

After at least three seconds without an accepted packet, a different session
can take over. An active recording is closed and a new recording starts with
previous-session provenance. Counters and tracker state restart. Old session
packets are rejected even if they arrive late. The option accepts a finite
minimum of two seconds and applies only to UDP. It does not allow changing
units or rate within an existing session. Manual reset clears retired-session
history; after 128 automatic changes, manual reset is required.

A host-time interruption longer than the stale threshold resets rhythm history
before recovery, including when the display callback did not execute during
that interruption and sample indices resume continuously. This prevents an
old experimental rate from carrying through a stalled connection.

See [DEVICE_PROTOCOL.md](DEVICE_PROTOCOL.md) for packet rules and limitations,
and [firmware/README.md](firmware/README.md) for the uncompiled synthetic ESP32
sender groundwork. The new Python recovery scenarios pass alongside the
existing tests. This does not establish firmware compilation or board timing.
