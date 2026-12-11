# Advanced target architecture — proposed upgrade

This target concept replaces the AD8232 plus ESP32 internal-ADC path with an
ADS1292R ECG analog front end and its integrated ADC. It is an architectural
recommendation for a later custom design, not a change to the current prototype
requirements or a verified bill of materials. There is no single optimal design
without cost, battery-runtime, size and acquisition-quality requirements.

Proposed signal path:

Electrodes → reviewed input protection/RF filtering → ADS1292R → SPI/data-ready
interrupt → ESP32 bounded sample buffer → Wi-Fi UDP → laptop display/recording.
The right-leg-drive path requires a separately reviewed current-limiting network.
RL is not circuit ground. One ECG channel is proposed. Three electrodes do not
make this a three-lead diagnostic ECG. Respiration measurement is not proposed.

TI specifies integrated 24-bit conversion, programmable gain, lead-off detection,
a right-leg-drive amplifier, SPI and selectable data rates including 250 SPS.
24 bits describes ADC output format, not guaranteed effective resolution,
measurement accuracy or clinical performance. Noise and filters require bench
verification. Check the AFE gain, input range, reference, power-up sequence and
unused-channel configuration in the actual design.

A protected removable battery, power switch and separately designed analog and
digital power branches supply the system. The analog supply must meet the AFE
requirements; the digital 3.3 V regulator must handle Wi-Fi peaks. Choose battery
capacity after measuring power consumption. A removable battery charged outside
the device avoids an external charging connection during acquisition. This does
not by itself establish patient safety.

Optional storage can buffer samples during outages, with explicit sample indices,
checksums and later recovery. The existing UDP protocol does not implement such
backfill, so storage recovery needs additional firmware and receiver design.
Battery gauge, status LED/button, strain relief and a nonconductive enclosure
are proposed; they are not implemented hardware features. Keep the sensitive
analog section away from the antenna and switching supplies and respect module
antenna keep-out. Board-specific layout review is required.

The enclosure drawing is an appearance concept, not a dimensioned mechanical
model. Circuit component values, regulator selections, protection/leakage design,
PCB layout, enclosure, firmware acquisition driver, packet representation for
ADC codes/calibrated units, safety review and verification remain open. The
existing firmware is a synthetic sender and cannot acquire this AFE unchanged.
Offline classifiers remain separate and are not validated for the new signal
chain. The current AD8232 prototype can still be used to learn acquisition before
considering this upgrade.

Human-connected testing must be supervised, battery powered and wireless, with
no USB, charger, mains adapter or wired instrument connection while electrodes
are attached. Neither a dedicated ECG IC nor a plastic case certifies safety.

Primary source: https://www.ti.com/lit/ds/symlink/ads1292r.pdf
