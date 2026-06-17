"""
detect.py — Production CLI Tool for Raspberry Pi Log Anomaly Detection.

Usage:
    python detect.py <logfile>                 # Basic detection
    python detect.py <logfile> --ai            # With AI-powered resolutions
    python detect.py <logfile> --report out    # Generate JSON + TXT reports
    python detect.py --train <logfile>         # Train and save models
    python detect.py --train <logfile> --loghub  # Train with Loghub augmentation
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from ensemble_detector import EnsembleDetector


def extract_context(filepath, line_no, before=10, after=5):
    """Extract surrounding context lines for a given line number."""
    try:
        with open(filepath, 'r', errors='replace') as f:
            all_lines = f.readlines()
    except:
        return None
    
    if not isinstance(line_no, int):
        return None
    
    idx = line_no - 1  # Convert to 0-indexed
    if idx < 0 or idx >= len(all_lines):
        return None
    
    start = max(0, idx - before)
    end = min(len(all_lines), idx + after + 1)
    
    return {
        'before': [l.rstrip() for l in all_lines[start:idx]],
        'anomaly': all_lines[idx].rstrip(),
        'after': [l.rstrip() for l in all_lines[idx+1:end]],
    }


def extract_bootargs(filepath):
    """Try to extract bootargs from the log file."""
    try:
        with open(filepath, 'r', errors='replace') as f:
            content = f.read()
    except:
        return None
    
    # Look for kernel command line
    m = re.search(r'Kernel command line:\s*(.*)', content)
    if m:
        return m.group(1).strip()
    # Look for bootargs in u-boot
    m = re.search(r'bootargs=(.*)', content)
    if m:
        return m.group(1).strip()[:200]
    return None


def determine_boot_phase(anomaly):
    """Determine which boot phase an anomaly belongs to."""
    model = anomaly.get('model', '')
    if 'UBOOT' in model:
        return 'U-Boot'
    return 'Kernel'


def generate_report(filepath, report, resolutions, detector):
    """Generate a structured report from the detection results."""
    critical = [a for a in report if a['severity'] == 'CRITICAL']
    warnings = [a for a in report if a['severity'] == 'WARNING']
    
    # Deduplicate LSTM sequence deviations (group into ranges)
    lstm_warnings = [a for a in warnings if a['model'] == 'LSTM']
    other_warnings = [a for a in warnings if a['model'] != 'LSTM']
    
    lstm_summary = None
    if lstm_warnings:
        lstm_lines = [a['line'] for a in lstm_warnings if isinstance(a['line'], int)]
        if lstm_lines:
            lstm_summary = {
                'count': len(lstm_warnings),
                'line_range': f"{min(lstm_lines)}-{max(lstm_lines)}",
                'avg_score': 0,
            }
            scores = []
            for a in lstm_warnings:
                m = re.search(r'Score ([\d\.]+)', a['reason'])
                if m:
                    scores.append(float(m.group(1)))
            if scores:
                lstm_summary['avg_score'] = sum(scores) / len(scores)
    
    # Determine boot result
    boot_result = "HEALTHY"
    if critical:
        uboot_critical = [a for a in critical if 'UBOOT' in a.get('model', '')]
        kernel_critical = [a for a in critical if 'KERNEL' in a.get('model', '')]
        if uboot_critical and not kernel_critical:
            boot_result = "FAILED (U-Boot phase errors, kernel may not have started)"
        elif kernel_critical:
            boot_result = "DEGRADED (kernel errors detected)"
        else:
            boot_result = "ANOMALOUS"
    
    bootargs = extract_bootargs(filepath)
    
    structured = {
        'file': os.path.basename(filepath),
        'analyzed_at': datetime.now().isoformat(),
        'summary': {
            'total_anomalies': len(report),
            'critical': len(critical),
            'warnings': len(warnings),
            'boot_result': boot_result,
            'bootargs': bootargs,
        },
        'critical_issues': [],
        'warnings_summary': [],
        'lstm_summary': lstm_summary,
        'models_used': list(set(a['model'] for a in report)),
    }
    
    # Critical issues with resolutions
    for a in critical:
        issue = {
            'line': a['line'],
            'phase': determine_boot_phase(a),
            'reason': a['reason'],
            'model': a['model'],
        }
        key = f"{a['line']}:{a['reason']}"
        if key in resolutions:
            issue['resolution'] = resolutions[key]
        structured['critical_issues'].append(issue)
    
    # Warnings (deduplicated)
    for a in other_warnings:
        warn_entry = {
            'line': a['line'],
            'phase': determine_boot_phase(a),
            'reason': a['reason'],
            'model': a['model'],
        }
        # Attach AI resolution for U-Boot IForest outliers
        key = f"{a['line']}:{a['reason']}"
        if key in resolutions:
            warn_entry['resolution'] = resolutions[key]
        structured['warnings_summary'].append(warn_entry)
    
    return structured


def print_report(structured):
    """Print a human-readable report to the console."""
    s = structured['summary']
    
    print(f"\n{'='*65}")
    print(f"  BOOT LOG ANALYSIS REPORT")
    print(f"{'='*65}")
    print(f"  File:       {structured['file']}")
    print(f"  Analyzed:   {structured['analyzed_at'][:19]}")
    print(f"  Boot Args:  {(s['bootargs'] or 'Not found')[:70]}")
    print(f"{'='*65}")
    print(f"\n  SUMMARY")
    print(f"  {'.'*55}")
    print(f"  Boot Result:       {s['boot_result']}")
    print(f"  Total Anomalies:   {s['total_anomalies']}")
    print(f"  Critical Issues:   {s['critical']}")
    print(f"  Warnings:          {s['warnings']}")
    print(f"  Models Used:       {', '.join(structured['models_used'])}")
    
    if structured['critical_issues']:
        print(f"\n  {'='*55}")
        print(f"  CRITICAL ISSUES")
        print(f"  {'='*55}")
        for i, issue in enumerate(structured['critical_issues'], 1):
            print(f"\n  {i}. [{issue['phase']}] Line {issue['line']}")
            print(f"     {issue['reason']}")
            if 'resolution' in issue:
                for line in issue['resolution'].split('\n'):
                    print(f"     >> {line}")
    
    if structured['warnings_summary']:
        print(f"\n  {'='*55}")
        print(f"  WARNINGS ({len(structured['warnings_summary'])} non-LSTM)")
        print(f"  {'='*55}")
        for w in structured['warnings_summary'][:10]:
            print(f"  - [{w['phase']}] Line {w['line']}: {w['reason'][:65]}")
            if 'resolution' in w:
                for line in w['resolution'].split('\n'):
                    print(f"    >> {line}")
        if len(structured['warnings_summary']) > 10:
            print(f"  ... and {len(structured['warnings_summary']) - 10} more warnings")
    
    if structured['lstm_summary']:
        ls = structured['lstm_summary']
        print(f"\n  LSTM Sequence Analysis: {ls['count']} deviations detected")
        print(f"    Line range: {ls['line_range']}, Avg score: {ls['avg_score']:.2f}")
    
    print(f"\n{'='*65}\n")


def save_report(structured, output_base):
    """Save report as JSON and TXT."""
    # JSON
    json_path = f"{output_base}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(structured, f, indent=2, default=str)
    
    # TXT (human-readable)
    txt_path = f"{output_base}.txt"
    import io
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    print_report(structured)
    sys.stdout = old_stdout
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(buffer.getvalue())
    
    return json_path, txt_path


def train_with_loghub(detector, base_log, loghub_path='loghub_data/Linux.log'):
    """Parse Loghub syslog format and train Drain3 templates on it."""
    print(f"Loading Loghub data from {loghub_path}...")
    
    syslog_pattern = re.compile(r'^[A-Za-z]+\s+\d+\s+\d+:\d+:\d+\s+\S+\s+kernel:\s+(.*)')
    
    loghub_payloads = []
    with open(loghub_path, 'r', errors='replace') as f:
        for line in f:
            m = syslog_pattern.match(line.strip())
            if m:
                payload = m.group(1).strip()
                if payload:
                    loghub_payloads.append(payload)
    
    print(f"  Found {len(loghub_payloads)} kernel messages in Loghub data")
    
    # Feed into Drain3 template miner to expand template vocabulary
    for payload in loghub_payloads:
        detector.miner.add_log_message(payload)
    
    print(f"  Drain3 templates expanded to: {len(detector.miner.drain.clusters)}")
    
    # Now train on the base log normally
    detector.train(base_log)
    return detector


def main():
    parser = argparse.ArgumentParser(
        description='Raspberry Pi Boot Log Anomaly Detector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detect.py logs2_5june.txt                      # Quick detection
  python detect.py logs2_5june.txt --ai                 # With AI resolutions
  python detect.py logs2_5june.txt --ai --report out    # Full report
  python detect.py --train logs3_5june.txt              # Train models
  python detect.py --train logs3_5june.txt --loghub     # Train with Loghub
        """
    )
    parser.add_argument('logfile', nargs='?', help='Log file to analyze')
    parser.add_argument('--train', metavar='FILE', help='Train models on this log file and save')
    parser.add_argument('--ai', action='store_true', help='Enable AI-powered resolutions (requires GROQ_API_KEY)')
    parser.add_argument('--ai-max-warnings', type=int, default=10, help='Max non-critical warnings to resolve via AI (default: 10, change as needed)')
    parser.add_argument('--report', metavar='NAME', help='Save report to NAME.json and NAME.txt')
    parser.add_argument('--loghub', action='store_true', help='Include Loghub data in training')
    parser.add_argument('--model-dir', default='models', help='Directory for saved models (default: models)')
    
    args = parser.parse_args()
    
    if not args.train and not args.logfile:
        parser.print_help()
        sys.exit(1)
    
    # ===== TRAINING MODE =====
    if args.train:
        print(f"Training on: {args.train}")
        detector = EnsembleDetector()
        
        if args.loghub:
            loghub_path = 'loghub_data/Linux.log'
            if os.path.exists(loghub_path):
                detector = train_with_loghub(detector, args.train, loghub_path)
            else:
                print(f"Warning: {loghub_path} not found. Training without Loghub.")
                detector.train(args.train)
        else:
            detector.train(args.train)
        
        detector.save_models(args.model_dir)
        print("Done! Models saved. You can now run: python detect.py <logfile>")
        return
    
    # ===== DETECTION MODE =====
    if not os.path.exists(args.logfile):
        print(f"Error: File not found: {args.logfile}")
        sys.exit(1)
    
    detector = EnsembleDetector()
    
    # Try to load saved models
    if not detector.load_models(args.model_dir):
        # No saved models — auto-train on logs3 or the provided file
        train_file = 'logs3_5june.txt'
        if not os.path.exists(train_file):
            train_file = args.logfile
        print(f"No saved models found. Auto-training on {train_file}...")
        detector.train(train_file)
        detector.save_models(args.model_dir)
    
    # Run detection
    t0 = time.time()
    report = detector.detect(args.logfile)
    detect_time = time.time() - t0
    
    # Get resolutions for ALL anomalies: critical first, then warnings up to cap
    resolutions = {}
    if args.ai:
        critical = [a for a in report if a['severity'] == 'CRITICAL']
        warnings = [a for a in report if a['severity'] != 'CRITICAL']
        # Cap non-critical resolutions (configurable via --ai-max-warnings)
        warnings_to_resolve = warnings[:args.ai_max_warnings]
        all_to_resolve = critical + warnings_to_resolve
        
        skipped = len(warnings) - len(warnings_to_resolve)
        print(f"\nResolving {len(all_to_resolve)} issues ({len(critical)} critical + {len(warnings_to_resolve)} warnings)...")
        if skipped > 0:
            print(f"  (Skipping {skipped} additional warnings — increase with --ai-max-warnings)")
        
        for a in all_to_resolve:
            line_no = a['line']
            context = extract_context(args.logfile, line_no) if isinstance(line_no, int) else None
            boot_phase = determine_boot_phase(a)
            bootargs = extract_bootargs(args.logfile)
            
            rca = detector.analyze_root_cause(
                anomaly=a,
                context_lines=context,
                boot_phase=boot_phase,
                bootargs=bootargs
            )
            key = f"{a['line']}:{a['reason']}"
            resolutions[key] = rca
    
    # Generate structured report
    structured = generate_report(args.logfile, report, resolutions, detector)
    structured['detection_time_seconds'] = round(detect_time, 3)
    
    # Print to console
    print_report(structured)
    
    # Save if requested
    if args.report:
        json_path, txt_path = save_report(structured, args.report)
        print(f"Reports saved:")
        print(f"  JSON: {json_path}")
        print(f"  TXT:  {txt_path}")


if __name__ == '__main__':
    main()
