# ECG packet protocol v1 and connection recovery

Each UDP datagram is one UTF-8 JSON object, at most 16,000 bytes:

```json
{"version":1,"session_id":"esp32sim_example","sequence":0,"first_sample":0,"sample_rate_hz":250,"units":"a.u.","samples":[0.1,0.2],"lead_off":null}
```

Use a new session_id on boot, sampling restart or configuration change. IDs
contain 1–64 ASCII letters, digits, underscores or hyphens. sequence counts
created packets starting at zero; first_sample counts sampled positions, not
successfully transmitted values. Advance both over a failed transmission.
Samples are ordered, finite numbers; batches contain 1–250 values. The source
may send a partial final batch. Rate must be an integer 100–1000 Hz; 250 Hz is
the current nominal hardware target. Version, sequence, first_sample and rate
must be JSON integers, not booleans. Sequence/sample indices are bounded at
2^53; first_sample plus batch length must also fit. Absolute sample values are
bounded by 1e9. units is a.u., adc_counts or mV; conversion requires calibration.
lead_off is true, false or null; null means unspecified, not confirmed contact.
The flag covers the entire packet. Raw samples are preserved even when flagged.

The receiver locks session, rate and units to the first accepted packet. It
rejects duplicate, overlapping, late/out-of-order and foreign-session packets.
It does not reorder or retransmit. Forward gaps count as missing samples and
sequence gaps as missing packets. A midstream join cannot infer earlier loss;
trailing loss cannot be inferred without a later packet. Nominal index time is
not synchronized to the laptop clock, and no UDP delivery acknowledgement is
provided. Authentication, discovery and encryption are not implemented.

Default recovery is manual: Reset stream closes an active recording, clears
counters and tracking, drains currently queued UDP packets, and allows the next
valid session. It does not authenticate that sender.

Optional `--reconnect-after 3` (UDP only, minimum 2 seconds) allows a different
session after no accepted data for the timeout. Rejected packets do not extend
that accepted-data deadline. On adoption the old recording is closed; if it
was recording, a new folder is opened with previous-session provenance. Display
and counters restart. Retired session IDs cannot regain control until manual
reset. At most 128 automatic transitions are retained; after that, reset is
required. A new sender is not automatically accepted while the current stream
is active. This is convenience for a trusted local network, not identity
verification. Rate/unit changes within the same ID are still rejected.

A long host-time interruption clears rhythm history before resumed packets,
even when indices remain contiguous. Missing index ranges also reset the
tracker. No data after two seconds shows STALE and withholds the displayed
rate. Pause plot does not pause reception or recording.
