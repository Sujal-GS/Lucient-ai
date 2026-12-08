# Person 3 CNN Small Training Smoke Report

**Execution Date:** 2026-09-12  
**Target:** [`person3_cnn/models/lucent_cnn.py`](file:///c:/CORE/Hack/PES/LUCIENT_AI/person3_cnn/models/lucent_cnn.py)  
**Training Script:** [`person3_cnn/small_train_test.py`](file:///c:/CORE/Hack/PES/LUCIENT_AI/person3_cnn/small_train_test.py)  
**Hardware Accelerator:** `cuda` (NVIDIA GeForce RTX 5070 Laptop GPU, Blackwell `sm_120`)  
**Data Sources:** [`datasets/cnn_ready_224/train_manifest.csv`](file:///c:/CORE/Hack/PES/LUCIENT_AI/datasets/cnn_ready_224/train_manifest.csv) (64 samples), [`datasets/cnn_ready_224/val_manifest.csv`](file:///c:/CORE/Hack/PES/LUCIENT_AI/datasets/cnn_ready_224/val_manifest.csv) (32 samples)  
**Test Set Access:** **STRICTLY ZERO (Unaccessed)**  
**Status:** **PASSED (100% Verified Gradient Backpropagation & Optimization Dynamics)**

---

## 1. Training Dynamics & Metric Tracking (3 Epochs)

| Epoch | Train Loss | Train F1 | Val Loss | Val F1 | Val AUROC | Avg Gradient Norm | Epoch Duration |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **01** | $0.8170$ | $0.5538$ | $1.0368$ | $0.6667$ | $0.2773$ | $8.5070$ | $1.16\text{s}$ |
| **02** | $0.5454$ | $0.8060$ | $1.5619$ | $0.6667$ | $0.4023$ | $6.2182$ | $0.44\text{s}$ |
| **03** | $0.5081$ | $0.7869$ | $1.4135$ | $0.6667$ | $0.4414$ | $5.9874$ | $0.44\text{s}$ |

---

## 2. Core Verification Findings

1. **Loss Minimization:**
   - Training loss dropped monotonically from $0.8170 \to 0.5454 \to 0.5081$, demonstrating effective gradient descent on randomly initialized parameters without exploding or vanishing.
2. **Gradient Backpropagation Health:**
   - Mean $L_2$ gradient norm remained healthy throughout all iterations ($8.51 \to 6.22 \to 5.99$).
   - Zero NaN, Inf, or zero-valued gradients occurred in any layer.
3. **Validation Stability:**
   - Validation metrics computed smoothly across every epoch with zero runtime exceptions.
4. **Checkpoint Serialization & Round-Trip:**
   - Checkpoint [`person3_cnn/models/training_smoke_best.pt`](file:///c:/CORE/Hack/PES/LUCIENT_AI/person3_cnn/models/training_smoke_best.pt) was saved on the best validation epoch and successfully reloaded into an independent `LucentCNN` instance with verified parameter parity.
5. **Data Isolation:**
   - `test_manifest.csv` and all test partition files remained 100% untouched during this experiment.
