# Third-Party Notices and Attribution

Original source code in this repository is Copyright (c) 2026 Jason Ng and licensed under the MIT License; original documentation, figures, and aggregate result files are licensed under CC BY 4.0 (see [`LICENSE`](LICENSE)).

This repository includes a small number of vendored third-party source files and references external libraries, datasets, and published evaluation instruments. Their copyright ownership and licence terms remain with their respective authors and are documented below.

---

## 1. Vendored Third-Party Files Included in This Repository

### A. Maxim Integrated MAXREFDES117# SpO₂ / Heart-Rate Algorithm
- **Files:**
  - `firmware/Arduino Nano 33/include/spo2_rd117.h`
  - `firmware/Arduino Nano 33/src/spo2_rd117.cpp`
- **Upstream source:** Vendored from SparkFun MAX3010x Pulse and Proximity Sensor Library v1.1.2 (`src/spo2_algorithm.h` / `src/spo2_algorithm.cpp`) for display-only comparison in [ADR-0010](docs/adr/0010-spo2-est-maxim-reference.md).
- **Local modifications:** Symbol prefixes renamed `maxim_*` → `rd117_*`, macro names prefixed with `RD117_`, lookup table and scratch arrays moved to `spo2_rd117.cpp`, AVR branch removed (`uint32_t` signature retained), and `<stdint.h>` used in place of `Arduino.h`.
- **Copyright & Licence Notice (reproduced verbatim from upstream header):**

```text
Copyright (C) 2015-2016 Maxim Integrated Products, Inc., All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL MAXIM INTEGRATED BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

Except as contained in this notice, the name of Maxim Integrated
Products, Inc. shall not be used except as stated in the Maxim Integrated
Products, Inc. Branding Policy.

The mere transfer of this software does not imply any licenses
of trade secrets, proprietary technology, copyrights, patents,
trademarks, maskwork rights, or any other form of intellectual
property whatsoever. Maxim Integrated Products, Inc. retains all
ownership rights.
```

### B. Robert Fraczkiewicz MAX30102 SpO₂ / Heart-Rate Algorithm
- **Files:**
  - `firmware/Arduino Nano 33/include/spo2_rfalg.h`
  - `firmware/Arduino Nano 33/src/spo2_rfalg.cpp`
- **Upstream source:** Vendored from [`github.com/aromring/MAX30102_by_RF`](https://github.com/aromring/MAX30102_by_RF) (commit `553ba61952012ad6e895532bb2bfda0e790a3beb`, `algorithm_by_RF.h` / `algorithm_by_RF.cpp`) as a serial-only comparison algorithm for [ADR-0010](docs/adr/0010-spo2-est-maxim-reference.md).
- **Local modifications:** Symbol prefixes renamed `rf_*` → `rfalg_*`, macros/constants prefixed with `RFALG_` / `rfalg_`, `<stdint.h>` and `<math.h>` used in place of `Arduino.h`, and `rfalg_reset()` added to reset carried peak-interval state on finger loss. Thresholds, HR range, and calibration curve are unchanged.
- **Copyright & Licence Notice (reproduced verbatim from upstream header):**

```text
Copyright (C) 2017 Robert Fraczkiewicz, All Rights Reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL ROBERT FRACZKIEWICZ BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

The mere transfer of this software does not imply any licenses
of trade secrets, proprietary technology, copyrights, patents,
trademarks, maskwork rights, or any other form of intellectual
property whatsoever. Robert Fraczkiewicz retains all
ownership rights.
```

### C. PlatformIO Project Scaffold README Files
- **Files:**
  - `firmware/Arduino Nano 33/include/README`
  - `firmware/Arduino Nano 33/lib/README`
  - `firmware/Arduino Nano 33/test/README`
- **Upstream source:** Default boilerplate files generated by PlatformIO Core (Apache License 2.0).

---

## 2. External Build & Runtime Dependencies (Not Vendored)

These packages are declared in `firmware/Arduino Nano 33/platformio.ini` or `requirements.txt` and installed separately by the user:

- **SparkFun MAX3010x Pulse and Proximity Sensor Library** (`^1.1.2`) — MIT License / Maxim Integrated notice
- **ArduinoBLE** (`^1.3.6`) — GNU Lesser General Public License v2.1 (LGPL-2.1)
- **PlatformIO `nordicnrf52` platform / ArduinoCore-mbed / ARM Mbed OS** — Apache License 2.0 / LGPL-2.1 (component-dependent)
- **Python host dependencies (`requirements.txt`):** NumPy (BSD-3-Clause), pandas (BSD-3-Clause), SciPy (BSD-3-Clause), scikit-learn (BSD-3-Clause), Matplotlib (PSF-based), PyTorch (BSD-3-Clause), wfdb (MIT), pyserial (BSD-3-Clause), pytest (MIT)

---

## 3. External Research Datasets (Not Redistributed)

No raw dataset waveforms, per-window tables, or per-patient derivative rows are included in this repository:

- **OpenOximetry Dataset** (PhysioNet, credentialed access) — governed by the **PhysioNet Restricted Health Data License**. Researchers must obtain credentialed access directly from PhysioNet and run the local scripts to regenerate derived tables. The offline dashboard replay file (`dashboard/replay_windows.js`) ships 20 synthetic demonstration rows only.
- **BIDMC PPG and Respiration Dataset** (PhysioNet, open access) — Open Data Commons Attribution License v1.0 (ODC-By 1.0).
- **Pulse Transit Time PPG Dataset** (PhysioNet, open access) — Open Data Commons Attribution License v1.0 (ODC-By 1.0).

---

## 4. Published Evaluation Instruments Referenced in `dashboard/survey_core.js`

- **System Usability Scale (SUS):** Brooke, J. (1996), "SUS: A 'quick and dirty' usability scale," in *Usability Evaluation in Industry*, Taylor & Francis.
- **Explanation Satisfaction Scale (items 1, 3, 6, 8):** Hoffman, R. R., Mueller, S. T., Klein, G., & Litman, J. (2018), *Metrics for Explainable AI: Challenges and Prospects*, arXiv:1812.04608.
