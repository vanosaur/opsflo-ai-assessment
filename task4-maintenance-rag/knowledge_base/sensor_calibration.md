# Sensor and Instrument Calibration Guide

This guide covers troubleshooting and calibration of process sensors such as pressure transmitters, temperature sensors (thermocouples and RTDs), level transmitters and flow meters.

## Common sensor faults

- Drift: the reading slowly moves away from the true value over weeks or months.
- Frozen or stuck reading: the value does not change even though the process changes. For pressure transmitters this is often caused by a blocked or closed impulse line or isolation valve.
- Erratic or noisy reading: the value jumps up and down. Common causes are loose terminals, damaged cable screens, poor earthing, or electrical interference from nearby motors and drives.
- Reading at zero or at the bottom of the range: often a broken wire, a failed sensor, or a lost power supply to the transmitter.
- Wrong reading after maintenance: check that the transmitter's configured range and units match the control system.

## 4-20 mA signal basics

Most transmitters send their reading as a 4-20 mA current signal, where 4 mA means the bottom of the measuring range (0%) and 20 mA means the top (100%). Because the "live zero" is 4 mA rather than 0 mA, a broken wire can be detected: the current drops to 0 mA. Many systems follow the NAMUR NE 43 recommendation, in which a current of 3.6 mA or below, or 21 mA or above, indicates a sensor fault rather than a real measurement.

## Troubleshooting a wrong reading

1. Compare the reading with an independent reference, such as a local gauge or a calibrated handheld instrument.
2. Measure the loop current with a multimeter and check that it matches the value shown in the control system.
3. Check the wiring, terminals and power supply to the transmitter.
4. For pressure and flow transmitters, check that impulse lines and isolation valves are open and not blocked.
5. Check the configuration (range, units and damping) against the instrument data sheet.

## Calibration procedure

1. Obtain a work permit and inform the control room operator. If the sensor is used for control or for a safety function, agree how the process will be protected while the sensor is out of service. Never bypass a safety interlock without formal authorisation.
2. Isolate the sensor from the process using the approved procedure.
3. Apply known reference values with a calibrator at several points across the range, for example 0%, 25%, 50%, 75% and 100%, first rising and then falling.
4. Record the "as found" readings before making any adjustment.
5. If the error is outside the allowed tolerance, adjust the zero first and then the span, and repeat the test.
6. Record the "as left" readings, label the instrument with the calibration date, and return it to service.

The reference instrument should be considerably more accurate than the sensor being calibrated; a ratio of at least 4 to 1 is a common rule of thumb.

## Safety-critical sensors

Some sensors protect people and equipment, for example boiler pressure transmitters, temperature sensors on pressure vessels, and gas detectors. A wrong or missing reading from one of these sensors must be treated as urgent, because the control or safety system may no longer see a dangerous condition. Follow the site procedure, which may require the process to be stopped until the sensor is repaired.

## Calibration intervals

Set calibration intervals from the manufacturer's recommendation and the sensor's importance, then adjust them using the "as found" history. If a sensor is always found within tolerance, the interval can be extended; if it is often found out of tolerance, the interval should be shortened.
