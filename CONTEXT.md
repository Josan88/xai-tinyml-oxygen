# Project Terminology & Glossary

This glossary defines the technical terms used across the codebase, firmware headers, architecture decision records (`docs/adr/`), and analysis documents for the explainable TinyML PPG oxygen-risk monitoring prototype.

This repository is an academic engineering prototype—**not a medical device**—and detection of blood oxygenation in human wearers is not established.

---

## Core Terms

### Low-Oxygen Risk
A binary window-level classification label defined as a window median `ScalcO2` below 90% in the OpenOximetry dataset. `ScalcO2` is arterial oxygen saturation estimated from end-tidal oxygen (`ETO2`), not a pulse-oximeter SpO₂ reading. The model output is a probability score for this retrospective label, not a blood-oxygen measurement or clinical diagnosis.

### Edge KAN (`ekan16`)
The final reported model (see [ADR-0011](docs/adr/0011-edge-kan-reported-model.md)): a Kolmogorov–Arnold network in the sense of Liu et al., placing one 8-coefficient cubic B-spline on each of its 192 input–hidden edges and 12 hidden–output edges, with no dense linear weight matrix and no bias (`16 -> 12 -> 1`, 1,632 parameters; firmware build flag `-DOXY_MODEL_EKAN`). It uses the same 16 inputs, header-aligned labels, cross-validation folds, 0.50 operating threshold, and `N = 2` confirmation rule as the earlier header-aligned TinyKAN.

### TinyKAN (Earlier Spline-Activation Network)
The compact spline-activation architecture used in earlier project milestones (`v1`, `v2`, `P5`): a dense linear projection followed by one univariate cubic B-spline per hidden node, a second linear projection, and one cubic B-spline on the scalar output (297 parameters for 14-input `v1`; 321 parameters for 16-input `v2`). Unlike the Edge KAN, TinyKAN applies splines on nodes rather than on edges.

### Baseline Model (`v1`) vs. Header-Aligned Model (`v2`)
- **Baseline model (`v1`):** 14 infrared-only PPG features evaluated against the initial window-export labels (52,090 windows, 162 recordings).
- **Header-aligned model (`v2`):** 16 features (14 infrared features plus `ratio_of_ratios` and `ir_perfusion_index`) evaluated against header-aligned labels with LED-drive-change windows removed (48,662 windows, 154 recordings; [ADR-0006](docs/adr/0006-header-aligned-labels-and-red-channel.md)).
- **`v3` and `P5`:** Exploratory artefact-filtering (`v3`, [ADR-0007](docs/adr/0007-v3-artefact-rows.md)) and 5-feature beat-level (`P5`, [ADR-0008](docs/adr/0008-p5-third-model-label0-reference.md)) variants retained in the repository for reproducibility.

### Mean-Perturbation Attribution
The on-device local explanation method. Each standardised feature `z_i` is replaced one at a time by a fixed reference value `r_i` (either `0.0` for the training mean, or the label-0 median reference `KAN_XAI_REF_Z[i]`), and the attribution is measured as the resulting change in risk probability:

$$\Delta_i = P(x) - P(x \text{ with } z_i = r_i)$$

For the Edge KAN, Layer 1 additivity allows all 16 deltas to be computed incrementally from one forward pass rather than 16 additional full forward passes.

### Label-0 Reference (`-DEKAN_XAI_REF_LABEL0` / `-DOXY_XAI_REF_LABEL0`)
An alternative explainer baseline vector storing the median standardised feature values computed over non-low-oxygen (`ScalcO2 >= 90%`) training windows (`edge_kan_xai_reference.h`, `kan_xai_reference_v2.h`). Replacing inputs toward this normoxic reference (which scores `P = 0.11` on `ekan16`, versus `P = 0.84` for the training mean) resolves the deletion-AOPC failure observed under the training-mean reference.

### Linear Coefficient Attribution
The host-side local attribution comparator for the L2 logistic regression baseline, computed directly as the product of each standardised feature and its linear weight (`z_i * w_i`). Logistic regression does not execute on the microcontroller.

### PPG Sliding Window & Sliding Stride
A contiguous 10-second window (500 samples at 50 Hz) stepped every 5.0 seconds (250 samples, 50% overlap). To match offline zero-phase filtering without whole-recording lookahead, each 10 s window is band-pass filtered (0.5–8.0 Hz, 4th-order Butterworth) inside a 20 s buffered context (5 s past + 5 s future context), so each decision is emitted 5 s after the window ends.

### Top-3 Explanation
The three input features with the largest absolute attribution magnitude `|Delta_i|`, ranked in descending order (ties broken by feature index) and transmitted over BLE with their signed values. Because ranking is by absolute magnitude, a top-3 feature may either raise (`Delta_i > 0`) or lower (`Delta_i < 0`) the risk probability.

### Deletion AOPC (Area Over the Perturbation Curve)
The quantitative explanation-faithfulness metric measuring the mean drop in predicted risk probability as input features are progressively replaced by the reference value in order of an attribution ranking, compared against random feature orderings ([ADR-0003](docs/adr/0003-xai-faithfulness-evaluation-via-deletion-auc.md)).

### Temporal Debounce (`N = 2` Confirmation)
The state-machine policy ([ADR-0005](docs/adr/0005-consecutive-window-risk-confirmation.md)) distinguishing a single flagged window (**Candidate**, `P >= 0.50`) from a **Confirmed** low-oxygen risk alert, which requires two consecutive Candidate windows to suppress transient single-window spikes.

### Hardware FPU Build (`*_fpu`)
Opt-in PlatformIO firmware environments (`firmware/Arduino Nano 33/fpu_flags.py`) that override PlatformIO's default `-mfloat-abi=soft` flag with `-mfloat-abi=softfp -mfpu=fpv4-sp-d16`, enabling Cortex-M4F hardware single-precision floating-point instructions while retaining ABI compatibility with precompiled Mbed OS core libraries.

### Standardization Header
A generated C/C++ header (`edge_kan_weights_v2.h`, `kan_model_weights*.h`) storing compile-time flash constants for feature means, standard deviations, and learned spline weights.

### ASCII Telemetry Payload
A pipe-delimited string transmitted over BLE GATT carrying display-only `SpO2 est`, risk state, explanation text, raw optical counts, signal quality status, top-3 signed feature attributions, optional pulse rate (`bpm`), and (on newer images) optional model saturation estimate and explainer reference tag (`label0`).

### SpO2 est (Display-Only)
Field 0 of the BLE telemetry packet and the serial `SpO2_est:` value. On `nano33ble_v2_f1a_spo2` ([ADR-0010](docs/adr/0010-spo2-est-maxim-reference.md)), it comes from the vendored Maxim MAXREFDES117 reference algorithm (displayed only in 70–100); other sensor images use a simplified red/IR formula. It is uncalibrated for this hardware, is not a model input, is excluded from all risk decisions and explanations, and is not a clinical SpO₂ measurement.

### Cycle-Derived Timing vs. Dual Latency Profiling
On-device latency figures reported in this repository are derived from the ARM Cortex-M4 DWT cycle counter at the nominal 64 MHz core clock during USB replay. External GPIO oscilloscope validation (planned as a second profiling channel) has not been performed.

### Session CSV Export
The client-side browser capability in `dashboard/` that exports live telemetry sessions locally without cloud storage or external database synchronisation.
