"""
evaluate.py — Run the ensemble detector on the labeled dataset
and compute Precision, Recall, F1-Score, and a Confusion Matrix.
"""
import csv
import os
from ensemble_detector import EnsembleDetector

def load_labels(csv_path='labels.csv'):
    """Load labels from CSV."""
    labels = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels[row['filename']] = {
                'is_dmesg': row['is_dmesg_log'] == 'True',
                'has_fatal': row['has_fatal_error'] == 'True',
                'error_types': row['error_types'],
                'line_count': int(row['line_count'])
            }
    return labels


def evaluate(log_dir='downloaded_logs', labels_csv='labels.csv', max_files=150):
    """
    Evaluate the detector against labeled ground truth.
    
    Ground Truth: labels.csv (has_fatal_error = True/False)
    Prediction:   detector.detect() returns any CRITICAL anomaly => predicted as anomalous
    """
    labels = load_labels(labels_csv)
    
    # Filter to only valid dmesg logs with enough lines
    valid_files = {
        f: v for f, v in labels.items()
        if v['is_dmesg'] and v['line_count'] >= 10
    }
    
    print(f"Found {len(valid_files)} valid dmesg logs for evaluation (out of {len(labels)} total)")
    
    # Limit to avoid very long run times
    files_to_test = list(valid_files.keys())[:max_files]
    print(f"Testing on {len(files_to_test)} files...\n")
    
    # Load saved models (or train if not available)
    detector = EnsembleDetector()
    if not detector.load_models('models'):
        print("No saved models found, training...")
        detector.train('logs3_5june.txt')
        detector.save_models('models')
    
    # Counters for confusion matrix
    TP = 0  # Ground truth=Fatal, Detector=Fatal
    FP = 0  # Ground truth=Clean, Detector=Fatal
    TN = 0  # Ground truth=Clean, Detector=Clean
    FN = 0  # Ground truth=Fatal, Detector=Clean
    
    details = []
    
    for i, filename in enumerate(files_to_test):
        filepath = os.path.join(log_dir, filename)
        ground_truth = valid_files[filename]['has_fatal']
        
        try:
            report = detector.detect(filepath)
        except Exception as e:
            print(f"  [SKIP] {filename}: {e}")
            continue
        
        # A detection is "positive" if any CRITICAL anomaly is found
        critical_found = any(a['severity'] == 'CRITICAL' for a in report)
        total_anomalies = len(report)
        
        if ground_truth and critical_found:
            TP += 1
            result = "TP [OK]"
        elif ground_truth and not critical_found:
            FN += 1
            result = "FN [MISS] (MISSED)"
        elif not ground_truth and critical_found:
            FP += 1
            result = "FP [MISS] (FALSE ALARM)"
        else:
            TN += 1
            result = "TN [OK]"
        
        details.append({
            'file': filename,
            'truth': 'FATAL' if ground_truth else 'CLEAN',
            'detected': 'FATAL' if critical_found else 'CLEAN',
            'result': result,
            'anomaly_count': total_anomalies
        })
        
        marker = "[OK]" if result.startswith("TP") or result.startswith("TN") else "[MISS]"
        print(f"  [{i+1}/{len(files_to_test)}] {marker} {filename[:45]:45s} Truth={('FATAL' if ground_truth else 'CLEAN'):5s} Det={('FATAL' if critical_found else 'CLEAN'):5s} ({total_anomalies} anomalies)")
    
    # Compute metrics
    total = TP + FP + TN + FN
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (TP + TN) / total if total > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"             EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted")
    print(f"                  FATAL    CLEAN")
    print(f"  Actual FATAL  [ {TP:4d}    {FN:4d} ]")
    print(f"  Actual CLEAN  [ {FP:4d}    {TN:4d} ]")
    print(f"\n  Metrics:")
    print(f"    Accuracy:   {accuracy:.2%}")
    print(f"    Precision:  {precision:.2%}  (of files flagged as FATAL, how many truly were?)")
    print(f"    Recall:     {recall:.2%}  (of truly FATAL files, how many did we catch?)")
    print(f"    F1 Score:   {f1:.2%}")
    print(f"\n  Totals: TP={TP}  FP={FP}  TN={TN}  FN={FN}")
    print(f"{'='*60}")
    
    # Show false negatives (missed errors) for debugging
    fn_list = [d for d in details if d['result'].startswith('FN')]
    if fn_list:
        print(f"\n  [!] Missed Fatal Errors (False Negatives):")
        for d in fn_list:
            print(f"    - {d['file']}")
    
    fp_list = [d for d in details if d['result'].startswith('FP')]
    if fp_list:
        print(f"\n  [!] False Alarms (False Positives):")
        for d in fp_list[:5]:
            print(f"    - {d['file']} ({d['anomaly_count']} anomalies)")
    
    return {
        'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN,
        'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': accuracy
    }


if __name__ == '__main__':
    evaluate(max_files=150)
