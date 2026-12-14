# Explainable TinyML for PPG Low-Oxygen Risk on a Microcontroller

Code, firmware, hardware enclosures, tests, and evidence for the final-year capstone project **Design and Implementation of a Lightweight Explainable TinyML Framework for Real-Time Oxygen Monitoring on Edge Devices** (Swinburne University of Technology Sarawak Campus, EAT40005 / EAT40006).

An Arduino Nano 33 BLE Sense Rev2 (nRF52840, ARM Cortex-M4F at 64 MHz) samples a MAX30102 optical PPG sensor at 50 Hz. Every 5 s it extracts 16 features from the preceding 10 s window, runs a Kolmogorov–Arnold network (KAN) to flag low-oxygen risk, computes a local mean-perturbation explanation on the device, and streams the flag and top-3 feature attributions over Bluetooth Low Energy (BLE) to a zero-dependency Web Bluetooth dashboard.

> **Research prototype — not a medical device.**
> "Low-oxygen risk" denotes a retrospective binary window label: a window median `ScalcO2` below 90% in the OpenOximetry dataset (`ScalcO2` is arterial oxygen saturation estimated from end-tidal oxygen, not a pulse-oximeter SpO₂ reading). This repository is an academic engineering prototype for developer and research evaluation only. It is **not a medical device**, makes **no clinical or diagnostic claim**, and has **not been validated to detect low oxygen in a human wearer**.

> **Datasets are not included.** Download the PhysioNet datasets into `data/physionet.org/files/`:
> - [OpenOximetry](https://physionet.org/) requires credentialed access under the **PhysioNet Restricted Health Data License**. No raw waveforms, per-window rows, or per-patient derivatives are redistributed in this repository. Run the notebooks and scripts locally to regenerate derived tables.
> - [BIDMC PPG and Respiration](https://physionet.org/content/bidmc/) and [Pulse Transit Time PPG](https://physionet.org/content/pulse-transit-time-ppg/) are open access.
>
> `outputs/` contains only paper figures, weight-only spline curves, and aggregate summary files (counts, means, and bootstrap intervals; zero per-window or per-patient rows). Per-window board replay reports are withheld under the PhysioNet licence and summarised in `docs/`. All Jupyter notebook outputs have been cleared, and the dashboard's offline replay uses **20 synthetic demonstration windows** (`dashboard/replay_windows.js`).

---

## Summary of Reported Results

The reported model is the **Edge KAN** (`ekan16`): a 16 → 12 → 1 Kolmogorov–Arnold network with an 8-coefficient cubic B-spline on every edge, no dense linear mix, and no bias (**1,632 parameters**, firmware flag `-DOXY_MODEL_EKAN`; see [ADR-0011](docs/adr/0011-edge-kan-reported-model.md) and [docs/edge-kan-results.md](docs/edge-kan-results.md)).

### Classification (RQ1)

Out-of-fold evaluation across five cross-validation folds on 48,662 header-aligned 10 s windows (154 recordings, 87 participants) at the frozen decision threshold `P >= 0.50`:

| Model / Protocol | AUC | Recall | Specificity |
| :--- | ---: | ---: | ---: |
| **Edge KAN (`ekan16`, recording-grouped)** | **0.923** | **86.7%** | **88.9%** |
| Logistic regression (same 16 inputs & folds) | 0.863 | 82.1% | 87.0% |
| Edge KAN (`ekan16`, participant-grouped) | 0.920 | 86.2% | 88.5% |
| Edge KAN (`ekan16`, `N = 2` confirmed alert, recording-grouped) | — | 84.8% | 90.1% |

- In a paired patient-cluster bootstrap (2,000 resamples, recording-grouped), the Edge KAN exceeds logistic regression by **+0.060 AUC** (95% CI 0.043 to 0.078) and **+4.6 percentage points recall** (95% CI 1.4 to 8.0), with no statistically distinguishable difference in specificity (+1.9 points).
- The Edge KAN meets the project gate (recall >= 80% and specificity >= 50%) in every fold; its lowest recording-grouped fold recall is **81.7%** ([figure manifest](outputs/ieee-paper-figures-edge-kan/manifest.json)).
- Across eight learners on the same folds, it ranks third by AUC behind random forest (0.934) and gradient boosting (0.931) ([learner comparison](docs/analysis-lamaakal-style.md), where the Edge KAN takes the earlier TinyKAN row).
- Most separation comes from the two red/infrared inputs (`ratio_of_ratios`, `ir_perfusion_index`); the same Edge KAN on the 14 infrared-only features (`ekan14`) reaches AUC **0.704**.

Sources: [`outputs/edge-kan-v1/cv_summary.json`](outputs/edge-kan-v1/cv_summary.json), [`outputs/edge-kan-v1/operating-point/summary.json`](outputs/edge-kan-v1/operating-point/summary.json), [`outputs/edge-kan-v1/paper-analyses/summary.json`](outputs/edge-kan-v1/paper-analyses/summary.json).

### Explanation Faithfulness (RQ2)

Full 16-step deletion AOPC on flagged windows (`P >= 0.50`; 27,586 windows in sample), comparing the firmware's `|Delta|` ranking against random feature order with 95% patient-bootstrap intervals ([`outputs/edge-kan-v1/paper-analyses/aopc_gain_intervals.csv`](outputs/edge-kan-v1/paper-analyses/aopc_gain_intervals.csv)):

| Reference value used for replacement | Firmware ranking | Random order | In-sample gain (95% CI) | Out-of-fold gain (95% CI) |
| :--- | ---: | ---: | :--- | :--- |
| Training mean (default sensor image) | 0.0096 | 0.0073 | +0.002 (−0.005 to +0.009) | −0.002 (−0.011 to +0.005) |
| Label-0 median (`ScalcO2 >= 90%`) | 0.721 | 0.377 | +0.344 (+0.336 to +0.351) | +0.350 (+0.341 to +0.358) |

With the training-mean reference, the full-curve ranking is not distinguishable from random on flagged windows because the training mean itself scores `P = 0.84` on the exported model (inside the high-risk region). With the label-0 median reference (which scores `P = 0.11`), the same ranking substantially beats random. A 32-permutation additive baseline-Shapley ranking produces the same pattern under both references ([`outputs/edge-kan-v1/additive-deletion/summary.json`](outputs/edge-kan-v1/additive-deletion/summary.json)), showing that the choice of reference—rather than the single-feature perturbation shortcut—governs deletion faithfulness.

### On-Device Verification, Latency & Memory (RQ3)

All hardware measurements were collected on an Arduino Nano 33 BLE Sense Rev2 (nRF52840, nominal 64 MHz) replaying the prepared OpenOximetry verification set over USB (BLE off; cycle-derived DWT timing):

| Metric | Software-float build (default) | Hardware-FPU build (`*_fpu`, opt-in) |
| :--- | ---: | ---: |
| Replayed decisions matching host | 1,243 / 1,243 | 1,243 / 1,243 |
| Max probability error vs host | 1.8 × 10⁻⁷ | 5.7 × 10⁻⁷ |
| Decision block, median (p95) | 433.9 ms (435.4 ms) | **19.71 ms (19.77 ms)** |
| Share of 5 s decision stride | 8.7% | **0.39%** |
| One Edge KAN forward pass | 4.32 ms | **0.49 ms** |
| Incremental XAI (`P` + 16 deltas) | 24.52 ms | **3.00 ms** |
| Sensor FIFO headroom (vs 640 ms) | 1.47× | **32.33×** |
| Timing image flash / static RAM | 342,772–345,220 B / 92,320 B | 340,660–343,084 B / 92,320 B |

- **Label-0 reference on hardware:** Rebuilt images switching only the explainer reference (`*_ref0`, `-DEKAN_XAI_REF_LABEL0`) reproduce all 1,243 / 1,243 host decisions (max error 1.8 × 10⁻⁷ in probability, 3.0 × 10⁻⁷ in deltas; median decision block 434.3 ms in software float; see [docs/edge-kan-label0-board-results.md](docs/edge-kan-label0-board-results.md)).
- **Hardware FPU builds:** PlatformIO's mbed builder appends `-mfloat-abi=soft` by default. The opt-in `*_fpu` environments (`firmware/Arduino Nano 33/fpu_flags.py`) enable `-mfloat-abi=softfp -mfpu=fpv4-sp-d16`, reproducing all 1,243 / 1,243 decisions with zero flag, confirmed-state, or top-3 differences versus software float (max `|Delta P|` 6.0 × 10⁻⁷) and delivering a **22.0× speedup** ([docs/edge-kan-fpu-results.md](docs/edge-kan-fpu-results.md), [`outputs/edge-kan-fpu/summary.json`](outputs/edge-kan-fpu/summary.json)).
- **Memory:** Whole-device peak RAM on the instrumented sampler probe image (`nano33ble_ekan_f1a_peakram_sampler`, finger on sensor, dashboard connected) is **86,640 to 87,392 B** (<= 33.3% of the 256 KiB SRAM). The live sensor image `nano33ble_ekan_f1a` uses 348,884 B of flash and 94,032 B of linker-reserved static RAM.

### Scope & Limitations

- **Exploratory retrospective evaluation:** Label header alignment and the two red/infrared ratio features were introduced after auditing the OpenOximetry recordings, and the Edge KAN replaced an earlier spline-activation model after its deletion test failed. No untouched external dataset was held back.
- **Recording vs participant generalisation:** Primary tables report recording-grouped folds (where a participant can appear in both training and test folds); participant-grouped folds are reported alongside them (AUC 0.920 vs 0.923).
- **Unmeasured hardware items:** Physical GPIO/oscilloscope latency validation, live-sensor FPU captures, FPU battery power draw, and unmodified live-image peak RAM (which requires an SWD probe) have not been measured. Peak RAM and BLE-connected loop timing were collected on the software-float training-mean images; the live label-0 image was verified idle only.
- **No varied-oxygen human validation:** The live bench capture (one seated wearer at rest, 179 s, 36 decisions, `P` = 0.02–0.45, none flagged) verifies the sensor, inference, and BLE path only—oxygen was not varied and no reference oximeter was worn. Ten of the 16 features scale with raw signal amplitude, and the firmware standardises MAX30102 counts using OpenOximetry statistics.

---

## Research Questions

- **RQ1 (Classification):** At threshold 0.50, how do the Edge KAN and logistic regression trade recall against specificity on header-aligned OpenOximetry windows?
- **RQ2 (Explanation Faithfulness):** Does firmware-style absolute-magnitude ranking of mean-perturbation attributions improve deletion AOPC relative to random order on the exported model?
- **RQ3 (On-Device Fidelity & Cost):** Does the Arduino Nano 33 BLE evaluate the same function as the host export, and at what latency and memory cost?

Logistic regression serves as a host-side prediction comparator and is not deployed to the microcontroller.

---

## System Architecture & Pipeline

```mermaid
graph TD
    A["MAX30102 Optical Sensor"] -->|"Raw Red/IR PPG, 50 Hz"| B["PPG Preprocessing"]
    B -->|"0.5–8 Hz Bandpass (20 s context)"| C["Sliding Window, 10 s / 5 s stride"]
    C -->|"Feature Extraction"| D["16 PPG Features"]
    D --> F2
    D --> F1
    subgraph MCU["On-Device — Arduino Nano 33 BLE Sense Rev2"]
        F2["Edge KAN Classifier (16 -> 12 -> 1, 1,632 params)"]
        G2["Incremental Mean-Perturbation XAI (1 + 16)"]
        F2 --> G2
    end
    subgraph HOST["Host Comparator (Not on MCU)"]
        F1["Logistic Regression (L2)"]
        G1["Linear Coefficient Attribution"]
        F1 --> G1
    end
    G2 --> H["Candidate / N=2 Confirmed Flag + Top-3 Explanation"]
    H -->|"BLE GATT"| I["Web Bluetooth Dashboard"]
```

Each decision evaluates a 500-sample (10 s) window sampled at 50 Hz, stepped every 250 samples (5 s). Each window is filtered with a 4th-order Butterworth bandpass filter (0.5–8.0 Hz) inside a 20 s buffered context (5 s past + 5 s future context). A window is marked **Candidate** when `P >= 0.50`, and two consecutive Candidate windows (**N = 2**, [ADR-0005](docs/adr/0005-consecutive-window-risk-confirmation.md)) raise a **Confirmed** flag.

For local explainability, each standardised input is replaced in turn with its reference value `r_i`:

$$\Delta_i = P(x) - P(x \text{ with input } i \text{ set to } r_i)$$

Because Layer 1 of the Edge KAN is a sum of per-edge univariate splines, the C++ inference engine ([`edge_kan_inference.h`](firmware/Arduino%20Nano%2033/include/edge_kan_inference.h)) updates only the affected edge contribution and recomputes Layer 2 incrementally rather than running 16 additional full forward passes. The top three features by `|Delta_i|` are transmitted over BLE with their signed values. An attribution reflects local model sensitivity to input replacement—not physiological causation.

### Input Features (16)

Fourteen features are computed from the band-passed infrared window; two dual-channel / normalised features divide pulsatile amplitude by raw baseline level (`ratio_of_ratios`, `ir_perfusion_index`). Ten of the sixteen features scale with signal amplitude. The `ScalcO2 < 90%` label is used solely for supervised training and is never a model input.

| Feature | Category | Description |
| :--- | :--- | :--- |
| `mean`, `std`, `minimum`, `maximum`, `value_range`, `rms` | Amplitude / Energy | Level, spread, extrema, range, and RMS of filtered IR window |
| `skewness`, `kurtosis` | Morphology | Asymmetry and peakedness of the amplitude distribution |
| `energy` | Energy | Sum of squared filtered samples |
| `derivative_std` | Derivative | Standard deviation of the first difference |
| `dominant_frequency_hz` | Spectral | Peak frequency of the 256-point Welch power spectrum |
| `bandpower_0_5_2_hz`, `bandpower_2_5_hz` | Spectral | Welch band power in 0.5–2.0 Hz and 2.0–5.0 Hz |
| `bandpower_ratio_0_5_2_to_2_5` | Spectral | Ratio of low-frequency to high-frequency band power |
| `ratio_of_ratios` | Dual-wavelength | `(std(filtered red) / mean(raw red)) / (std(filtered IR) / mean(raw IR))` |
| `ir_perfusion_index` | Perfusion | `std(filtered IR) / mean(raw IR)` |

---

## Reproducing Results & Running Tests

### 1. Python Environment & Self-Contained Tests

Install the pinned host dependencies (recorded on Python 3.14; verified on Python 3.12+):

```bash
pip install -r requirements.txt
```

Run the self-contained Python test suite (requires no PhysioNet datasets or local board captures):

```bash
pytest --ignore=tests/test_feature_audit.py --ignore=tests/test_qualification_probe.py -k "not (CommittedCaptureTests or ArchiveSelectionTests or SamplerAnalyserTests or ArchiveBindingTests or test_label_is_median_below_90_on_every_row or test_band_counts_on_real_table or test_y95_counts_on_real_table or test_94_96_sensitivity_counts_on_real_table or test_label_swap_on_real_table)"
```

`tests/test_feature_audit.py` and `tests/test_qualification_probe.py` are CLI drivers for compiled host C++ probes and accept probe executable paths as arguments. Tests that read `data/` or excluded local `outputs/` captures require downloading the PhysioNet datasets and re-running the pipeline stages below.

Run the zero-dependency Node.js dashboard and survey tests (Node 18+):

```bash
node dashboard/test_dashboard_core.js
node dashboard/test_dashboard_view.js
node dashboard/test_survey_core.js
node dashboard/test_server.js
```

### 2. Full Offline Analysis Pipeline (Requires PhysioNet Datasets)

After placing the downloaded PhysioNet datasets under `data/physionet.org/files/`, stages run in the following order. Write-once scripts refuse to overwrite existing output directories, so move tracked summary folders in `outputs/edge-kan-v1/` aside (or pass `--output`) before rerunning:

1. **Canonical window export:** Run [`notebooks/10_openox_canonical_window_export.ipynb`](notebooks/10_openox_canonical_window_export.ipynb), then `python scripts/export_openox_windows_v2.py` to generate `outputs/openox-v2/window_features.csv`.
2. **Comparator predictions:** `python scripts/train_tinykan_v2.py` generates the shared-fold logistic regression and earlier spline-network predictions.
3. **Baseline & comparator analyses:** `python scripts/analyze_lamaakal_style.py` generates `outputs/analysis-lamaakal-style-v1/`.
4. **Edge KAN training, export & parity:** `python scripts/train_edge_kan.py {cv,final,parity,aopc,size}` ([pre-registration](docs/edge-kan-preregistration.md)).
5. **Paper analyses & additive deletion:** `python scripts/edge_kan_paper_analyses.py` ([pre-registration](docs/edge-kan-paper-analyses-preregistration.md)) and `python scripts/edge_kan_additive_deletion.py` ([pre-registration](docs/edge-kan-additive-deletion-preregistration.md)).
6. **Figures & spline curves:** `python scripts/make_ieee_paper_figs_edge_kan.py`, `python scripts/make_ieee_pipeline_figure_edge_kan.py`, and `python scripts/make_ieee_spline_figure_edge_kan.py` write [`outputs/ieee-paper-figures-edge-kan/`](outputs/ieee-paper-figures-edge-kan/) and [`outputs/edge-kan-v1/spline-curves/`](outputs/edge-kan-v1/spline-curves/README.md).

### 3. Firmware Build & Flashing (PlatformIO)

The PlatformIO project is located in [`firmware/Arduino Nano 33/`](firmware/Arduino%20Nano%2033/). The default `nano33ble` environment preserves the historical 14-feature v1 build; specify an explicit Edge KAN environment when building or uploading:

| PlatformIO Environment | Description |
| :--- | :--- |
| `nano33ble_ekan_f1a` | Live sensor + BLE image: MAX30102, Edge KAN (`ekan16`), training-mean XAI reference |
| `nano33ble_ekan_f1a_ref0` | Live sensor + BLE image with label-0 median XAI reference (`-DEKAN_XAI_REF_LABEL0`) |
| `nano33ble_ekan_pipeline_timing` | USB replay image for deployed pipeline parity and cycle timing (`_ref0` for label-0; `_fpu` for hardware FPU) |
| `nano33ble_ekan_context_timing` | USB replay image for isolated forward/XAI kernel cycle timing (`_fpu` for hardware FPU) |
| `nano33ble_ekan_context_parity` | USB replay image for all-16-delta parity (`_ref0` for label-0; `_fpu` for hardware FPU) |
| `nano33ble_ekan_f1a_peakram_sampler` | Instrumented peak-RAM sampler probe image |

```bash
cd "firmware/Arduino Nano 33"
pio run -e nano33ble_ekan_f1a -t upload
```

`-DOXY_MODEL_EKAN` swaps only the scorer inside [`include/oxygen_risk_pipeline.h`](firmware/Arduino%20Nano%2033/include/oxygen_risk_pipeline.h); windowing, filtering, feature extraction, threshold, and `N = 2` debounce remain shared across builds. Board replay verification uses `python scripts/replay_edge_kan_board.py {parity,timing,pipeline,host-check} --port <COM port>` (add `--fpu` or `--ref0` for those builds; requires the locally prepared OpenOximetry replay set).

### 4. Web Bluetooth Dashboard

- **Offline synthetic demo:** Open [`dashboard/index.html`](dashboard/index.html) directly in any modern browser to inspect the 20 synthetic demonstration windows.
- **Live BLE telemetry & local survey server:** Web Bluetooth requires a secure context (`http://localhost:8000`) in Chrome or Edge. Start the local server from the repository root:

```bash
node dashboard/server.js
```

Then open `http://localhost:8000` and click **Connect** to pair with a live sensor image advertising `OxygenRiskDemo`. See [`dashboard/README.md`](dashboard/README.md) for BLE packet details and survey configuration.

---

## Repository Structure

- [`firmware/Arduino Nano 33/`](firmware/Arduino%20Nano%2033/): PlatformIO project for Arduino Nano 33 BLE Sense Rev2.
  - [`src/main.cpp`](firmware/Arduino%20Nano%2033/src/main.cpp): 50 Hz sensor acquisition, 5 s decision loop, and BLE telemetry.
  - [`include/oxygen_risk_pipeline.h`](firmware/Arduino%20Nano%2033/include/oxygen_risk_pipeline.h): Portable C++ streaming pipeline (host- and MCU-compilable).
  - [`include/edge_kan_inference.h`](firmware/Arduino%20Nano%2033/include/edge_kan_inference.h): FP32 Edge KAN inference engine with incremental mean-perturbation XAI.
  - [`include/edge_kan_weights_v2.h`](firmware/Arduino%20Nano%2033/include/edge_kan_weights_v2.h): Exported `ekan16` spline weights and standardisation parameters.
  - [`include/edge_kan_xai_reference.h`](firmware/Arduino%20Nano%2033/include/edge_kan_xai_reference.h): Exported label-0 median XAI reference vector.
  - [`fpu_flags.py`](firmware/Arduino%20Nano%2033/fpu_flags.py): Opt-in PlatformIO build hook enabling Cortex-M4F hardware FPU instructions.
- [`dashboard/`](dashboard/): Zero-dependency Web Bluetooth dashboard, synthetic demo replay, usability survey web app, and Node.js unit tests.
- [`hardware/`](hardware/): Parametric OpenSCAD and Python CAD enclosure designs (`finger-pocket-v0`, `simple-box-v0`, `simple-box-v1`) with STL/STEP exports.
- [`scripts/`](scripts/): Training, export, evaluation, calibration, hardware replay, and figure-generation Python scripts.
- [`docs/`](docs/): Architecture Decision Records ([`docs/adr/`](docs/adr/)), study pre-registrations, runbooks, and results write-ups. Start with [`docs/edge-kan-results.md`](docs/edge-kan-results.md), [`docs/edge-kan-label0-board-results.md`](docs/edge-kan-label0-board-results.md), and [`docs/edge-kan-fpu-results.md`](docs/edge-kan-fpu-results.md).
- [`outputs/`](outputs/): Paper figures ([`ieee-paper-figures-edge-kan/`](outputs/ieee-paper-figures-edge-kan/)), learned edge splines ([`edge-kan-v1/spline-curves/`](outputs/edge-kan-v1/spline-curves/README.md)), and aggregate summary files.
- [`notebooks/`](notebooks/): Cleared-output Jupyter notebooks covering dataset audits, window export, and baseline exploration.
- [`tests/`](tests/): Python unit tests, C++ unit tests (`CMakeLists.txt`), host parity probes, and synthetic-only test fixtures.
- [`CONTEXT.md`](CONTEXT.md): Project terminology and architecture glossary.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md): Attribution and licence notices for vendored third-party components and external datasets.

---

## Earlier Models (Development Lineage)

Earlier project milestones used **TinyKAN**, a compact spline-activation network (dense linear mix followed by one cubic B-spline per hidden node and one on the output—distinct from Liu et al.'s edge-spline KAN). Its firmware environments remain buildable for reproducibility:

- **v1 (`nano33ble`):** 14 infrared inputs, 297 parameters, evaluated on the initial window-export labels (52,090 windows, 162 recordings). At threshold 0.50 it achieved 76.7% recall and 39.4% specificity (logistic regression comparator: 85.9% recall, 26.4% specificity; see [`docs/operating-point-calibration.md`](docs/operating-point-calibration.md)) and did not meet the dual gate.
- **v2 (`nano33ble_v2_*`, "Spline Network"):** 16 inputs (adding `ratio_of_ratios` and `ir_perfusion_index`) on header-aligned labels ([ADR-0006](docs/adr/0006-header-aligned-labels-and-red-channel.md)), 321 parameters. It met the detection gate (AUC 0.908, recall 89.3%, specificity 86.8%), but output-spline clamping caused its training-mean explanation ranking to score worse than random under deletion, motivating the Edge KAN ([ADR-0011](docs/adr/0011-edge-kan-reported-model.md)).
- **P5 (`nano33ble_p5_*`):** Five beat-level inputs with a label-0 reference, built as an exploratory side-branch not reported in the main paper ([ADR-0008](docs/adr/0008-p5-third-model-label0-reference.md)).

### Historical Board Verification Milestones

- **v1 board replay:** Passed a locked-set replay of 2,464 windows under the local-scale parity contract (max probability error ~8.3 × 10⁻⁷; [`docs/evidence-summary-2026-10.md`](docs/evidence-summary-2026-10.md)).
- **v1 / v2 peak RAM:** Measured on the sampler probe image with finger on sensor and dashboard connected: 80,552–81,392 B (v1) and 86,576–87,348 B (v2) ([`docs/technical-remaining-review.md`](docs/technical-remaining-review.md), [`docs/peak-ram-runbook.md`](docs/peak-ram-runbook.md)).
- **Mobile gateway deferral:** Architectural rationale for using Web Bluetooth instead of a native mobile background gateway is documented in [`docs/decisions/ADR-002-mobile-gateway-and-background-sync.md`](docs/decisions/ADR-002-mobile-gateway-and-background-sync.md).

---

## Licence & Attribution

- **Original code:** MIT License (Copyright (c) 2026 Jason Ng).
- **Documentation, figures, and aggregate result files (`docs/`, `*.md`, `outputs/`):** CC BY 4.0.
- **Vendored third-party components and external dataset terms:** See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
