// Synthetic demonstration windows (20 rows; no OpenOximetry or patient data).
// Provided so the offline dashboard, usability survey demo, and unit tests run
// without redistributing PhysioNet Restricted Health Data License derivatives.
// Credentialed OpenOximetry researchers can regenerate local replay rows with:
//   node dashboard/build_replay.js
// (Do not commit or redistribute OpenOximetry-derived rows.)
const REPLAY_WINDOWS = [
  {
    "window_id": "TP-01",
    "firmware_probability": 0.420,
    "top1_feature": "energy",
    "top1_delta": 0.160,
    "top2_feature": "minimum",
    "top2_delta": 0.090,
    "top3_feature": "mean",
    "top3_delta": 0
  },
  {
    "window_id": "TP-02",
    "firmware_probability": 0.620,
    "top1_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top1_delta": 0.055,
    "top2_feature": "kurtosis",
    "top2_delta": 0.040,
    "top3_feature": "maximum",
    "top3_delta": 0.025
  },
  {
    "window_id": "TP-03",
    "firmware_probability": 0.580,
    "top1_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top1_delta": 0.050,
    "top2_feature": "kurtosis",
    "top2_delta": 0.035,
    "top3_feature": "maximum",
    "top3_delta": 0.020
  },
  {
    "window_id": "TP-04",
    "firmware_probability": 0.545,
    "top1_feature": "kurtosis",
    "top1_delta": 0.075,
    "top2_feature": "maximum",
    "top2_delta": 0.035,
    "top3_feature": "dominant_frequency_hz",
    "top3_delta": -0.030
  },
  {
    "window_id": "TP-05",
    "firmware_probability": 0.485,
    "top1_feature": "kurtosis",
    "top1_delta": 0.065,
    "top2_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top2_delta": -0.040,
    "top3_feature": "maximum",
    "top3_delta": 0.035
  },
  {
    "window_id": "FP-01",
    "firmware_probability": 0.415,
    "top1_feature": "energy",
    "top1_delta": 0.155,
    "top2_feature": "minimum",
    "top2_delta": 0.105,
    "top3_feature": "value_range",
    "top3_delta": -0.010
  },
  {
    "window_id": "FP-02",
    "firmware_probability": 0.610,
    "top1_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top1_delta": 0.050,
    "top2_feature": "kurtosis",
    "top2_delta": 0.030,
    "top3_feature": "std",
    "top3_delta": -0.020
  },
  {
    "window_id": "FP-03",
    "firmware_probability": 0.570,
    "top1_feature": "kurtosis",
    "top1_delta": 0.060,
    "top2_feature": "maximum",
    "top2_delta": 0.035,
    "top3_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top3_delta": 0.030
  },
  {
    "window_id": "FP-04",
    "firmware_probability": 0.540,
    "top1_feature": "kurtosis",
    "top1_delta": 0.065,
    "top2_feature": "maximum",
    "top2_delta": 0.030,
    "top3_feature": "minimum",
    "top3_delta": 0.020
  },
  {
    "window_id": "FP-05",
    "firmware_probability": 0.475,
    "top1_feature": "kurtosis",
    "top1_delta": 0.055,
    "top2_feature": "maximum",
    "top2_delta": 0.035,
    "top3_feature": "dominant_frequency_hz",
    "top3_delta": -0.030
  },
  {
    "window_id": "TN-01",
    "firmware_probability": 0.140,
    "top1_feature": "kurtosis",
    "top1_delta": -0.120,
    "top2_feature": "skewness",
    "top2_delta": -0.015,
    "top3_feature": "dominant_frequency_hz",
    "top3_delta": -0.010
  },
  {
    "window_id": "TN-02",
    "firmware_probability": 0.280,
    "top1_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top1_delta": -0.115,
    "top2_feature": "dominant_frequency_hz",
    "top2_delta": -0.030,
    "top3_feature": "kurtosis",
    "top3_delta": -0.020
  },
  {
    "window_id": "TN-03",
    "firmware_probability": 0.365,
    "top1_feature": "dominant_frequency_hz",
    "top1_delta": 0.140,
    "top2_feature": "skewness",
    "top2_delta": 0.110,
    "top3_feature": "kurtosis",
    "top3_delta": -0.075
  },
  {
    "window_id": "TN-04",
    "firmware_probability": 0.435,
    "top1_feature": "dominant_frequency_hz",
    "top1_delta": -0.085,
    "top2_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top2_delta": 0.040,
    "top3_feature": "maximum",
    "top3_delta": 0.030
  },
  {
    "window_id": "TN-05",
    "firmware_probability": 0.490,
    "top1_feature": "kurtosis",
    "top1_delta": 0.045,
    "top2_feature": "maximum",
    "top2_delta": 0.040,
    "top3_feature": "std",
    "top3_delta": -0.035
  },
  {
    "window_id": "FN-01",
    "firmware_probability": 0.506,
    "top1_feature": "kurtosis",
    "top1_delta": 0.065,
    "top2_feature": "dominant_frequency_hz",
    "top2_delta": -0.035,
    "top3_feature": "maximum",
    "top3_delta": 0.030
  },
  {
    "window_id": "FN-02",
    "firmware_probability": 0.470,
    "top1_feature": "bandpower_ratio_0_5_2_to_2_5",
    "top1_delta": 0.055,
    "top2_feature": "skewness",
    "top2_delta": -0.050,
    "top3_feature": "kurtosis",
    "top3_delta": -0.045
  },
  {
    "window_id": "FN-03",
    "firmware_probability": 0.410,
    "top1_feature": "std",
    "top1_delta": 0.190,
    "top2_feature": "rms",
    "top2_delta": 0.145,
    "top3_feature": "mean",
    "top3_delta": 0.120
  },
  {
    "window_id": "FN-04",
    "firmware_probability": 0.330,
    "top1_feature": "std",
    "top1_delta": 0.115,
    "top2_feature": "minimum",
    "top2_delta": -0.095,
    "top3_feature": "value_range",
    "top3_delta": -0.090
  },
  {
    "window_id": "FN-05",
    "firmware_probability": 0.160,
    "top1_feature": "kurtosis",
    "top1_delta": -0.250,
    "top2_feature": "std",
    "top2_delta": -0.020,
    "top3_feature": "skewness",
    "top3_delta": 0.015
  }
];

if (typeof module !== 'undefined' && module.exports) module.exports = REPLAY_WINDOWS;
if (typeof globalThis !== 'undefined') globalThis.REPLAY_WINDOWS = REPLAY_WINDOWS;
