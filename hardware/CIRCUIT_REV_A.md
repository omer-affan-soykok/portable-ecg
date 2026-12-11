# Circuit Rev A — assumed common boards

This is an external module-level circuit schematic: U1, U2 and U3 are complete
purchased boards. Their onboard regulators, filtering and other circuitry are
not redrawn. It is not a bare-IC PCB design, a Proteus simulation project, or a
patient-safety validated circuit. The drawing assumes the specific boards below;
clone pin orders and circuitry may differ. Board header numbers are not ESP32
chip package pin numbers. Review before building.

| Reference | Proposed part/value |
| --- | --- |
| U1 | Espressif ESP32-DevKitC V4 with classic ESP32-WROOM-32 family module |
| U2 | SparkFun AD8232 SEN-12650 breakout, v1.0 schematic |
| U3 | Pololu S13V10F5 5 V buck-boost module, item 4083 |
| BT1 | Three AA alkaline cells in series, nominal 4.5 V; keyed holder |
| S1 | SPST power switch rated for expected battery current |
| D1 | SS14 Schottky series polarity-protection diode; verify current/thermal margin |
| R1, R2 | 10 kΩ, 1%, proposed ADC divider |
| C1 | 10 µF ceramic, ≥10 V, regulator input bypass |
| C2 | 47 µF electrolytic, ≥10 V, output bulk; observe polarity |
| C3 | 100 nF ceramic near U2 supply |
| C4 | 10 µF ceramic, ≥6.3 V, near U2 supply |
| C5 | 100 nF ceramic, ADC-node bypass |
| J1 | Logical RA/LA/RL electrode connector; actual cable pinout must be verified |

Authoritative connectivity is in circuit_rev_a_connections.csv. Grounds are the
common battery-side circuit reference; this is not earth ground. RL connects to
the breakout's driven-reference electrode connection, never directly to GND.

Power enters U1 at J2.19 (5V), with return at J2.14 (GND). The onboard regulator's
3.3 V is taken from J2.1 to U2. Supply capacity, switching noise and transient
response need measurement; added capacitors do not guarantee a clean ECG rail.
Only one power source is allowed. USB and external power must not be connected
simultaneously with this supply. This draft is not a battery charging circuit.
Series diode drop means regulator input falls below its minimum before the
battery pack reaches zero; stop operation within specified regulator limits.
Check battery/holder current capability, switch/diode heating and enclosure
insulation before use. U3 has no reverse-polarity protection, hence D1.

U2 OUTPUT → R1 → ECG_ADC → U1 J2.5 GPIO34 (ADC1_CH6). R2 and C5 connect from
ECG_ADC to GND. Ideal divider gain is 0.5. With a low-impedance source, its
Thevenin resistance is 5 kΩ and C5 gives approximately 318 Hz corner frequency.
This is an input divider/bypass proposal, not a verified anti-alias design for
250 Hz acquisition. The SparkFun module has onboard filtering; assess the whole
response and noise with the actual board. ESP32 attenuation and calibration must
be configured. Divider scaling alone does not convert to electrode mV or remove
the AD8232 output bias/gain. Do not apply raw MIT-BIH mV assumptions to ADC codes.

U2 LO+ → U1 J2.9 GPIO25; U2 LO− → U1 J2.10 GPIO26. Configure digital inputs with
internal pulls disabled. U2 SDN → +3V3 holds the device enabled. On the cited
SparkFun board SDN already has an onboard pull-up; a direct high is appropriate
only when no other output drives that net. Clone shutdown/filter circuitry must
be checked. J1 labels identify logical electrodes, not guaranteed jack contact
positions or universal cable colors. Do not infer wiring from cable color alone.

No acquisition firmware has yet been implemented for this circuit. Existing
ESP32 sketch sends a synthetic signal only. Proteus symbols do not automatically
provide functional ESP32 Wi-Fi or AD8232 simulation models; no simulation has
been run or claimed here. The PNG is a schematic illustration; use the connection
table and sources when recreating the design in an EDA tool.

Start testing with no human attached and a suitable non-human signal source.
Human-connected operation requires supervision, battery-powered wireless use,
and no USB, charging, mains adapter or wired test-instrument connection while
electrodes are attached. An educational breakout design is not certified medical
isolation or verified patient protection.

Sources:
- ESP32 header/power reference: https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html
- SparkFun breakout schematic: https://cdn.sparkfun.com/datasheets/Sensors/Biometric/AD8232_Heart_Rate_Monitor_v10.pdf
- Regulator reference: https://www.pololu.com/product/4083
