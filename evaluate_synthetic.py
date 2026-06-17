"""
evaluate_synthetic.py — Evaluate the detector against the synthetic fault-injected dataset.
Uses the manifest.csv as ground truth.
"""
import csv
import os
from ensemble_detector import EnsembleDetector


def evaluate_synthetic(log_dir='synthetic_logs', manifest_csv='synthetic_logs/manifest.csv'):
    """Run the detector on every synthetic log and compute metrics."""
    
    # Load manifest
    manifest = {}
    with open(manifest_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest[row['filename']] = {
                'has_fatal': row['has_fatal'] == 'True',
                'fault_type': row['fault_type'],
            }
    
    print(f"Loaded {len(manifest)} synthetic logs from manifest")
    
    # Train detector
    detector = EnsembleDetector()
    detector.train('logs3_5june.txt')
    
    TP = FP = TN = FN = 0
    results_by_fault = {}
    
    for filename, meta in sorted(manifest.items()):
        filepath = os.path.join(log_dir, filename)
        ground_truth = meta['has_fatal']
        fault_type = meta['fault_type']
        
        try:
            report = detector.detect(filepath)
        except Exception as e:
            print(f"  [SKIP] {filename}: {e}")
            continue
        
        critical_found = any(a['severity'] == 'CRITICAL' for a in report)
        
        if ground_truth and critical_found:
            TP += 1; result = "TP"
        elif ground_truth and not critical_found:
            FN += 1; result = "FN"
        elif not ground_truth and critical_found:
            FP += 1; result = "FP"
        else:
            TN += 1; result = "TN"
        
        # Track per-fault-type
        if fault_type not in results_by_fault:
            results_by_fault[fault_type] = {'correct': 0, 'total': 0}
        results_by_fault[fault_type]['total'] += 1
        if result in ('TP', 'TN'):
            results_by_fault[fault_type]['correct'] += 1
        
        status = "[OK]" if result in ('TP', 'TN') else "[MISS]"
        print(f"  {status:6s} {filename:45s} Fault={fault_type:20s} Truth={'FATAL' if ground_truth else 'CLEAN':5s} Det={'FATAL' if critical_found else 'CLEAN':5s} ({len(report)} anomalies)")
    
    total = TP + FP + TN + FN
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (TP + TN) / total if total > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"        SYNTHETIC DATASET EVALUATION")
    print(f"{'='*60}")
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                  FATAL    CLEAN")
    print(f"  Actual FATAL  [ {TP:4d}    {FN:4d} ]")
    print(f"  Actual CLEAN  [ {FP:4d}    {TN:4d} ]")
    print(f"\n  Metrics:")
    print(f"    Accuracy:   {accuracy:.2%}")
    print(f"    Precision:  {precision:.2%}")
    print(f"    Recall:     {recall:.2%}")
    print(f"    F1 Score:   {f1:.2%}")
    print(f"\n  Per Fault-Type Accuracy:")
    for fault, stats in sorted(results_by_fault.items()):
        acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        print(f"    {fault:25s} {stats['correct']}/{stats['total']} ({acc:.0%})")
    print(f"{'='*60}")


if __name__ == '__main__':
    evaluate_synthetic()
