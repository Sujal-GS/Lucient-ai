"""Diagnostic script: Evaluates sample media across all forensic signals.

Compares Xception vs Scratch-Trained LucentCNN side-by-side to verify
that both signals operate independently and provide complementary evidence.
"""

import os
import sys
import json
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent / "Lucent-main [backend]" / "Lucent-main" / "backend"
os.chdir(str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from lucent import config, pipeline, lucent_cnn

def main():
    print("=" * 80)
    print("LUCENT.AI -- MULTI-SIGNAL FORENSIC COMPARISON DIAGNOSTIC")
    print("=" * 80)
    
    clf = lucent_cnn.get_classifier()
    print(f"[*] LucentCNN Checkpoint: {clf.checkpoint_path}")
    print(f"[*] LucentCNN Epoch:      {clf.checkpoint_epoch}")
    print(f"[*] LucentCNN Parameters: {clf.param_count:,d}")
    print(f"[*] LucentCNN Device:     {clf.device_name}")
    print(f"[*] Xception Model ID:    {config.VISUAL_MODEL_ID}")
    print("=" * 80)

    # Test cases from processed data
    data_dir = BACKEND_DIR / "data" / "processed_ffpp_corrected"
    
    test_samples = [
        {
            "name": "Genuine FF++ (Real)",
            "path": data_dir / "test" / "real" / "original__864_f00.jpg",
            "ground_truth": "REAL",
            "mime_type": "image/jpeg"
        },
        {
            "name": "Manipulated FF++ (Deepfakes)",
            "path": data_dir / "test" / "fake" / "Deepfakes__860_905_f00.jpg",
            "ground_truth": "FAKE",
            "mime_type": "image/jpeg"
        },
        {
            "name": "Manipulated FF++ (Face2Face)",
            "path": data_dir / "test" / "fake" / "Face2Face__861_858_f00.jpg",
            "ground_truth": "FAKE",
            "mime_type": "image/jpeg"
        },
        {
            "name": "Manipulated FF++ (FaceSwap)",
            "path": data_dir / "test" / "fake" / "FaceSwap__862_047_f00.jpg",
            "ground_truth": "FAKE",
            "mime_type": "image/jpeg"
        },
        {
            "name": "Manipulated FF++ (NeuralTextures)",
            "path": data_dir / "test" / "fake" / "NeuralTextures__863_853_f00.jpg",
            "ground_truth": "FAKE",
            "mime_type": "image/jpeg"
        }
    ]

    results = []

    for s in test_samples:
        p = s["path"]
        if not p.exists():
            print(f"[!] Warning: Sample path not found: {p}")
            continue

        print(f"\n---> Analyzing: {s['name']}")
        print(f"     Path: {p}")
        print(f"     Ground Truth: {s['ground_truth']}")

        res = pipeline.run_analysis(
            case_id=f"diag_{p.stem}",
            file_path=str(p),
            filename=p.name,
            mime_type=s["mime_type"],
            debug=True
        )

        visual_score = res["scores"].get("visual")
        cnn_score = res["scores"].get("scratch_cnn")
        fft_score = res["scores"].get("fft")
        prov_score = res["scores"].get("provenance")
        final_score = res["scores"].get("final")
        risk_tier = res["risk"]["tier"]
        risk_label = res["risk"]["label"]

        # Preds: score >= 50 is Fake, < 50 is Real
        visual_pred = "FAKE" if visual_score is not None and visual_score >= 50.0 else "REAL"
        cnn_pred = "FAKE" if cnn_score is not None and cnn_score >= 50.0 else "REAL"
        agreement = "AGREE" if visual_pred == cnn_pred else "DISAGREE"

        record = {
            "name": s["name"],
            "ground_truth": s["ground_truth"],
            "visual_xception_score": visual_score,
            "visual_xception_pred": visual_pred,
            "scratch_cnn_score": cnn_score,
            "scratch_cnn_pred": cnn_pred,
            "signal_agreement": agreement,
            "fft_score": fft_score,
            "provenance_score": prov_score,
            "fused_final_score": final_score,
            "risk_tier": risk_tier,
            "risk_label": risk_label,
            "evidence_signals": [e["signal"] for e in res["evidence"]]
        }
        results.append(record)

        print(f"     [Xception Score]:   {visual_score} -> Prediction: {visual_pred}")
        print(f"     [Lucent CNN Score]: {cnn_score} -> Prediction: {cnn_pred}")
        print(f"     [Signals Agree?]:   {agreement} (GT: {s['ground_truth']})")
        print(f"     [FFT Score]:        {fft_score}")
        print(f"     [Provenance Score]: {prov_score}")
        print(f"     [Fused Score]:      {final_score} (Tier: {risk_label})")
        print(f"     [Evidence Items]:   {', '.join(record['evidence_signals'])}")

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE:")
    print("=" * 80)
    print(f"{'Sample Name':<38} | {'GT':<5} | {'Xception':<9} | {'LucentCNN':<10} | {'Agree?':<8} | {'Fused':<6} | {'Risk Tier'}")
    print("-" * 80)
    for r in results:
        print(f"{r['name'][:38]:<38} | {r['ground_truth']:<5} | {str(r['visual_xception_score']):<9} | {str(r['scratch_cnn_score']):<10} | {r['signal_agreement']:<8} | {str(r['fused_final_score']):<6} | {r['risk_label']}")
    print("=" * 80)

    # Save to file
    with open(BACKEND_DIR.parent.parent.parent / "person3_cnn" / "diagnostic_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[+] Diagnostic results saved to person3_cnn/diagnostic_comparison.json")

if __name__ == "__main__":
    main()
