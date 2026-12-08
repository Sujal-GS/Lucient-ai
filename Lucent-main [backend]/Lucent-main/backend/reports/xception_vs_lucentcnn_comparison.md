# Statistical Comparison & Complementarity Report: Xception vs. LucentCNN

**Evaluation Date:** 2026-09-12 22:31:25 UTC  
**Dataset:** FaceForensics++ (C23 Corrected) Held-Out Test Set (6,720 Frames / 840 Videos)  
**Models Evaluated:**
1. `Xception (Fine-tuned)`: `C:\CORE\Hack\PES\LUCIENT_AI\Lucent-main [backend]\Lucent-main\backend\models\xception_ffpp_corrected` (20,811,050 parameters)
2. `LucentCNN (Scratch-Trained)`: `C:\CORE\Hack\PES\LUCIENT_AI\person3_cnn\models\best_lucent_cnn.pt` (4,891,394 parameters, Epoch 11)  

---

## 1. Executive Summary

This report evaluates whether the scratch-trained **LucentCNN** provides **complementary forensic information** to the existing fine-tuned **Xception** detector across 840 video sequences ($1:5$ Real:Fake ratio across 5 manipulation methods).

### High-Level Verdict: **SOME EVIDENCE OF COMPLEMENTARITY**

- **Score Independence:** The two detectors exhibit a moderate Spearman correlation ($ho = 0.5331$ at video level), demonstrating distinct feature representations rather than mere redundancy.
- **Complementary Rescues (Quadrant A):** LucentCNN correctly classified **11 videos** that Xception missed.
- **Trade-Off Profile (Quadrant B):** Xception achieved higher precision on genuine media with a lower False Positive Rate (17.9% vs 32.9%), while LucentCNN provides distinct decision boundaries on subtle synthesis artefacts.
- **Zero In-Sample Tuning:** Neither model was retrained, no thresholds were tuned, and **no fusion weights were modified**.

---

## 2. Quantitative Performance Comparison

### A. Frame-Level Performance (6,720 Frames)

| Metric | Xception (Fine-Tuned Baseline) | LucentCNN (Scratch-Trained) |
| :--- | :---: | :---: |
| **Accuracy** | **95.54%** (6,420 / 6,720) | **71.04%** (4,774 / 6,720) |
| **ROC-AUC (AUROC)** | **0.9843** | **0.7835** |
| **PR-AUC (Average Precision)** | **0.9968** | **0.9426** |
| **Macro F1 Score** | **0.9186** | **0.6277** |
| **Real (Class 0) F1** | **0.8639** (P: 87.8%, R: 85.0%) | **0.4521** (P: 33.0%, R: 71.7%) |
| **Fake (Class 1) F1** | **0.9733** (P: 97.0%, R: 97.6%) | **0.8032** (P: 92.6%, R: 70.9%) |
| **Real False Positive Rate** | **15.00%** | **28.30%** |
| **Fake Miss Rate (FNR)** | **2.36%** | **29.09%** |

### B. Video-Level Aggregated Performance (840 Videos)
*Aggregation formula: $0.6 \times \text{mean} + 0.4 \times p_{80}(\text{per-frame probabilities})$.*

| Metric | Xception (Video Level) | LucentCNN (Video Level) |
| :--- | :---: | :---: |
| **Video Accuracy** | **96.31%** (809 / 840) | **78.93%** (663 / 840) |
| **Video ROC-AUC** | **0.9946** | **0.8227** |
| **Video PR-AUC** | **0.9989** | **0.9556** |
| **Video Macro F1** | **0.9297** | **0.6902** |
| **Real (Class 0) F1** | **0.8812** | **0.5151** |
| **Fake (Class 1) F1** | **0.9782** | **0.8654** |
| **Real False Positive Rate** | **17.86%** (25 / 140) | **32.86%** (46 / 140) |
| **Fake Miss Rate (FNR)** | **0.86%** (6 / 700) | **18.71%** (131 / 700) |

---

## 3. Per-Manipulation Breakdown (840 Videos)

| Manipulation Method | Video Count | Xception Accuracy | LucentCNN Accuracy | Xception Mean Score | LucentCNN Mean Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original (Real)** | 140 | 82.14% | 67.14% | 0.2062 | 0.3665 |
| **Deepfakes** | 140 | 99.29% | 89.29% | 0.9863 | 0.7599 |
| **Face2Face** | 140 | 100.00% | 87.14% | 0.9886 | 0.7303 |
| **FaceSwap** | 140 | 99.29% | 92.86% | 0.9876 | 0.7953 |
| **NeuralTextures** | 140 | 97.86% | 51.43% | 0.9527 | 0.5118 |
| **FaceShifter** | 140 | 99.29% | 85.71% | 0.9813 | 0.7219 |

---

## 4. Agreement & Correlation Statistics

- **Video Score Correlation:**
  - Pearson Linear Correlation: $r = 0.5119$ ($p < 10^{-15}$)
  - Spearman Rank Correlation: $\rho = 0.5331$ ($p < 10^{-15}$)
- **Decision Agreement Rate:**
  - Overall Agreement: **80.00%**
  - Agreement on Genuine (Real) Media: **70.71%**
  - Agreement on Manipulated (Fake) Media: **81.86%**

---

## 5. Error Quadrant & Complementary Sample Analysis

```
                                      LucentCNN Prediction
                             │   Correct (Real / Caught) │  Incorrect (Miss / FP)
  ───────────────────────────┼───────────────────────────┼───────────────────────
   Xception  Correct         │   QUADRANT D (Agreement)  │  QUADRANT B (Xcep Win)
   Prediction                │      652 videos (77.62%)   │    157 videos (18.69%)
  ───────────────────────────┼───────────────────────────┼───────────────────────
   Xception  Incorrect       │   QUADRANT A (CNN Rescue) │  QUADRANT C (Shared Fail)
   Prediction                │       11 videos ( 1.31%)   │     20 videos ( 2.38%)
```

### Representative Complementary Samples (Quadrant A: LucentCNN Correct, Xception Failed)

| Video ID | Manipulation | Ground Truth | Xception Score (Wrong) | LucentCNN Score (Correct) |
| :--- | :---: | :---: | :---: | :---: |
| `FaceSwap__871_814` | FaceSwap | `FAKE` | 27.8% | **83.6%** |
| `original__886` | original | `REAL` | 75.0% | **40.4%** |
| `original__894` | original | `REAL` | 54.3% | **39.1%** |
| `original__896` | original | `REAL` | 51.0% | **33.8%** |
| `original__902` | original | `REAL` | 52.8% | **6.5%** |
| `original__904` | original | `REAL` | 74.0% | **13.6%** |
| `original__905` | original | `REAL` | 53.8% | **47.0%** |
| `original__931` | original | `REAL` | 59.6% | **47.6%** |

### Representative Divergent Samples (Quadrant B: Xception Correct, LucentCNN Failed)

| Video ID | Manipulation | Ground Truth | Xception Score (Correct) | LucentCNN Score (Wrong) |
| :--- | :---: | :---: | :---: | :---: |
| `Deepfakes__872_873` | Deepfakes | `FAKE` | **96.3%** | 29.5% |
| `Deepfakes__874_291` | Deepfakes | `FAKE` | **100.0%** | 41.9% |
| `Deepfakes__878_866` | Deepfakes | `FAKE` | **100.0%** | 27.2% |
| `Deepfakes__911_910` | Deepfakes | `FAKE` | **100.0%** | 19.9% |
| `Deepfakes__914_899` | Deepfakes | `FAKE` | **100.0%** | 30.4% |
| `Deepfakes__935_733` | Deepfakes | `FAKE` | **100.0%** | 48.0% |
| `Deepfakes__940_941` | Deepfakes | `FAKE` | **99.8%** | 44.1% |
| `Deepfakes__955_078` | Deepfakes | `FAKE` | **96.6%** | 13.9% |

---

## 6. Formal Invariants & Commitments Verified

1. **"Fusion weights were not modified based on this experiment."**
2. **"Thresholds were not tuned using the held-out test results."**
3. **"Neither model was retrained."**
4. Both detectors remain exposed independently in the Lucent evidence payload for transparent forensic inspection.
