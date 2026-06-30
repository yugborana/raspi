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
    
    # Determine boot result (smarter classification)
    boot_result = "HEALTHY"
    
    # Check if the log shows a successful boot completion
    boot_completed = False
    try:
        with open(filepath, 'r', errors='replace') as f:
            content = f.read()
        # Check for common boot completion markers
        if ('Boot Successful!' in content or 
            'Reached target' in content or
            'Started Login Service' in content or
            'login:' in content.split('\n')[-20:] if len(content.split('\n')) > 20 else False):
            boot_completed = True
        # Check if log ends with kernel running (no panic)
        last_lines = content.strip().split('\n')[-5:]
        has_panic = any('panic' in l.lower() for l in last_lines)
        has_end_marker = any('Boot Successful!' in l or 'systemd' in l for l in last_lines)
        if has_end_marker and not has_panic:
            boot_completed = True
    except:
        pass
    
    if critical:
        uboot_critical = [a for a in critical if 'UBOOT' in a.get('model', '')]
        kernel_critical = [a for a in critical if 'UBOOT' not in a.get('model', '')]
        if uboot_critical and not kernel_critical:
            boot_result = "FAILED (U-Boot phase errors, kernel may not have started)"
        elif kernel_critical:
            # Check if boot still completed despite errors
            if boot_completed:
                boot_result = "COMPLETED WITH ERRORS (boot finished but issues detected)"
            else:
                # Check for fatal panics vs recoverable errors
                has_panic = any('panic' in a.get('reason', '').lower() or 'crash' in a.get('reason', '').lower() for a in kernel_critical)
                if has_panic:
                    boot_result = "FAILED (kernel panic)"
                else:
                    boot_result = "DEGRADED (kernel errors detected)"
        else:
            boot_result = "ANOMALOUS"
    elif warnings and not boot_completed:
        boot_result = "HEALTHY (with warnings)"
    elif boot_completed:
        if warnings:
            boot_result = "HEALTHY (with warnings)"
        else:
            boot_result = "HEALTHY"
    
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
    
    # ===== AI SWEEP: Use Groq as a DETECTION model =====
    # Send a log summary to the AI and ask it to find anything the models missed.
    # This is the ultimate safety net — 1 API call regardless of log size.
    if args.ai and detector.groq_client:
        try:
            with open(args.logfile, 'r', errors='replace') as f:
                all_lines = f.readlines()
            
            # Build a compact log summary: first 50 + last 50 lines
            if len(all_lines) > 100:
                summary_lines = all_lines[:50] + ['\n... (middle lines omitted) ...\n'] + all_lines[-50:]
            else:
                summary_lines = all_lines
            log_summary = ''.join(summary_lines)
            
            # List already-detected issues so the AI doesn't repeat them
            already_found = []
            for a in report:
                already_found.append(f"  Line {a['line']}: {a['reason']} [{a['severity']}]")
            already_str = '\n'.join(already_found[:20]) if already_found else '  (none detected yet)'
            
            sweep_prompt = f"""You are analyzing a Raspberry Pi boot log for errors.

The following issues have ALREADY been detected by automated models:
{already_str}

Below is a summary of the log (first 50 + last 50 lines):
---
{log_summary[:4000]}
---

TASK: Identify any ADDITIONAL errors, warnings, or anomalies that were NOT already detected above.
Focus on: driver failures, hardware errors, configuration mistakes, timeout patterns, missing components.
Ignore normal informational messages.

Reply with ONLY a JSON array of objects, each with:
  {{"line_hint": "approximate text from the log line", "reason": "short description", "severity": "CRITICAL or WARNING"}}

If there are NO additional issues, reply with: []"""
            
            sweep_response = detector.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a Linux kernel log analysis expert. Return only valid JSON."},
                    {"role": "user", "content": sweep_prompt}
                ],
                model="llama-3.3-70b-versatile",
                max_tokens=500,
                temperature=0.1
            )
            
            sweep_text = sweep_response.choices[0].message.content.strip()
            
            # Parse the AI response
            import json as _json
            try:
                # Extract JSON array from response (handle markdown code blocks)
                if '```' in sweep_text:
                    sweep_text = sweep_text.split('```')[1]
                    if sweep_text.startswith('json'):
                        sweep_text = sweep_text[4:]
                
                ai_findings = _json.loads(sweep_text)
                if isinstance(ai_findings, list):
                    for finding in ai_findings[:5]:  # Cap at 5 AI-detected issues
                        # Try to find the actual line number
                        hint = finding.get('line_hint', '')
                        matched_line = None
                        if hint:
                            for i, l in enumerate(all_lines):
                                if hint[:30] in l:
                                    matched_line = i + 1
                                    break
                        
                        report.append({
                            'line': matched_line or '?',
                            'reason': f"AI Sweep: {finding.get('reason', 'Unknown')}",
                            'severity': finding.get('severity', 'WARNING'),
                            'model': 'AI_SWEEP',
                            'raw': hint
                        })
                    if ai_findings:
                        print(f"  AI Sweep found {len(ai_findings)} additional issue(s)")
            except (_json.JSONDecodeError, ValueError):
                pass  # AI didn't return valid JSON — skip silently
        except Exception as e:
            print(f"  AI Sweep skipped: {e}")
    
    # Get resolutions for ALL anomalies: critical first, then warnings up to cap
    resolutions = {}
    critical = [a for a in report if a['severity'] == 'CRITICAL']
    warnings = [a for a in report if a['severity'] != 'CRITICAL']
    if args.ai:
        # Deduplicate similar warnings before calling Groq
        # Group by normalized reason to avoid 10 API calls for the same error type
        warnings_non_lstm = [a for a in warnings if a['model'] != 'LSTM']
        
        # Build dedup map: group similar warnings
        seen_reasons = {}
        deduplicated_warnings = []
        for a in warnings_non_lstm:
            reason = a['reason']
            # Normalize: strip line-specific details
            norm_key = reason.split('(')[0].strip()  # e.g., "Large timing gap" without "(5.00s)"
            if 'Timing gap cluster' in reason:
                norm_key = 'timing_gap_cluster'
            if 'auto-detected' in reason:
                norm_key = reason.split('->')[1].strip()[:30] if '->' in reason else norm_key
            
            if norm_key not in seen_reasons:
                seen_reasons[norm_key] = a
                deduplicated_warnings.append(a)
            # else: skip duplicate
        
        warnings_to_resolve = deduplicated_warnings[:args.ai_max_warnings]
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
