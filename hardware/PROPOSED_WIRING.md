# Proposed portable ECG hardware — conceptual wiring

This is a planning sketch, not a finalized patient-safe circuit or PCB schematic.
Exact ESP32 and AD8232 breakout models have not been confirmed. No pin numbers,
ADC conditioning component values, battery chemistry or regulator part are
finalized. The diagram does not certify electrical safety.

| From | To | Status |
| --- | --- | --- |
| ECG cable RA / LA / RL | Corresponding AD8232 breakout electrode terminals | Confirm actual cable markings; RL is a driven reference, not ground |
| Protected battery | Switch then suitable 3.3 V regulator | Select regulator for battery voltage and ESP32 Wi-Fi load |
| Regulated 3.3 V | AD8232 3.3 V and supported ESP32 supply input | Confirm board's power path; do not assume VIN accepts 3.3 V |
| Circuit GND | Regulator, AD8232 GND and ESP32 GND | Common battery-side reference only |
| AD8232 OUTPUT | Verified conditioning/range stage then ESP32 ADC1 input | Input range, attenuation and protection design pending |
| AD8232 LO+ / LO− | Two suitable ESP32 digital inputs | Pin assignment and logic levels require board review |
| AD8232 SDN | Board-specific shutdown handling | Check existing breakout bias; do not assume floating is valid |
| ESP32 Wi-Fi UDP | Laptop receiver | Wireless only; no wired laptop connection during human-connected testing |

On classic ESP32, ADC2 is shared with Wi-Fi; ADC1 is the proposed analog input.
GPIO34 is one possible ADC1 input on classic ESP32, not a universal ESP32-family
pin assignment. The drawing deliberately does not choose a pin before the board
is identified. AD8232 output can approach supply rails; setting a nominal 3.3 V
supply does not establish ADC accuracy, usable full-scale range or protection.
Its biased output is not the same as calibrated electrode ECG amplitude in mV.
Breakout filter characteristics also need review against the acquisition rate.

Human-connected tests require appropriate supervision and battery-powered,
wireless operation. No USB, charging connection, mains adapter, oscilloscope,
or other wired instrument connection while electrodes are attached. Battery
power alone does not make an arbitrary circuit medically safe. First firmware
and transport tests should use the synthetic sender without electrodes.

Sources:
- SparkFun AD8232 breakout hookup guide: https://learn.sparkfun.com/tutorials/ad8232-heart-rate-monitor-hookup-guide/all
- Espressif classic ESP32 ADC documentation: https://docs.espressif.com/projects/esp-idf/en/v4.2.4/esp32/api-reference/peripherals/adc.html

Firmware currently provides only a synthetic UDP sender; actual ADC acquisition,
lead-off integration, timing validation and calibration remain unimplemented.
