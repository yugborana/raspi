"""
label_dataset.py — Auto-label the downloaded_logs directory.

Scans each file for known fatal signatures, classifies the type of log,
and outputs a labels.csv with ground truth for evaluation.
"""
import os
import re
import csv

FATAL_PATTERNS = [
    (r'kernel panic', 'Kernel Panic'),
    (r'end kernel panic', 'Kernel Panic'),
    (r'kernel bug at', 'Kernel BUG'),
    (r'internal error:\s*oops', 'Kernel Oops'),
    (r'oops.*fatal exception', 'Kernel Oops'),
    (r'null pointer dereference', 'NULL Pointer Dereference'),
    (r'segfault', 'Segfault'),
    (r'unable to handle kernel', 'Kernel Exception'),
    (r'out of memory.*kill process', 'OOM Kill'),
    (r'rcu.*detected stall', 'RCU Stall'),
    (r'stack.*protector.*corrupted', 'Stack Corruption'),
    (r'i/o error.*dev.*mmc', 'SD Card I/O Error'),
    (r'ext4.*error', 'Filesystem Error'),
    (r'vfs.*cannot open root device', 'Root FS Mount Failure'),
    (r'attempted to kill init', 'Init Process Killed'),
    (r'not syncing', 'Kernel Panic (not syncing)'),
]

# Patterns that indicate this is NOT a useful dmesg/boot log
NON_LOG_PATTERNS = [
    r'^cat /proc/',             # Command output, not a log
    r'^diff\s',                 # Diff output
    r'^---\s.*\+\+\+',         # Patch file
    r'^make\[',                 # Build log
    r'^\s*LD\s+',              # Linker output
    r'^\s*CC\s+',              # Compiler output
    r'^#include',              # Source code
    r'^CONFIG_',               # Kernel config
]

def classify_file(filepath):
    """Classify a single log file. Returns (is_dmesg, has_fatal, error_types, line_count)."""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
            lines = content.split('\n')
    except Exception:
        return False, False, [], 0
    
    line_count = len(lines)
    
    # Skip tiny files (< 4 lines) — too small to be meaningful
    if line_count < 4:
        return False, False, [], line_count
    
    # Check if this looks like a dmesg/kernel/boot log
    dmesg_indicators = 0
    non_log_indicators = 0
    
    sample = lines[:min(20, line_count)]
    for line in sample:
        # Standard dmesg format: [  timestamp] message
        if re.search(r'^\[\s*[\d\.]+\]', line):
            dmesg_indicators += 1
        # Syslog format: Month Day HH:MM:SS host kernel:
        if re.search(r'^[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+.*kernel', line):
            dmesg_indicators += 1
        # U-Boot format
        if 'U-Boot' in line or 'Starting kernel' in line:
            dmesg_indicators += 1
        # Non-log indicators
        for pattern in NON_LOG_PATTERNS:
            if re.search(pattern, line):
                non_log_indicators += 1
    
    is_dmesg = dmesg_indicators >= 2 and non_log_indicators < 3
    
    # If it's not a proper log, still check for fatal content (some short snippets are valid)
    if not is_dmesg and dmesg_indicators == 0:
        # Check full content for dmesg lines
        full_dmesg = len(re.findall(r'^\[\s*[\d\.]+\]', content, re.MULTILINE))
        if full_dmesg >= 3:
            is_dmesg = True
    
    # Check for fatal error patterns
    error_types = set()
    content_lower = content.lower()
    for pattern, error_type in FATAL_PATTERNS:
        if re.search(pattern, content_lower):
            error_types.add(error_type)
    
    has_fatal = len(error_types) > 0
    return is_dmesg, has_fatal, sorted(error_types), line_count


def label_all(log_dir='downloaded_logs', output_csv='labels.csv'):
    """Scan all files in log_dir and produce labels.csv."""
    results = []
    
    files = sorted([f for f in os.listdir(log_dir) if f.endswith('.txt')])
    print(f"Scanning {len(files)} files in {log_dir}/...")
    
    total_dmesg = 0
    total_fatal = 0
    total_clean = 0
    total_non_log = 0
    
    for filename in files:
        filepath = os.path.join(log_dir, filename)
        is_dmesg, has_fatal, error_types, line_count = classify_file(filepath)
        
        if is_dmesg:
            total_dmesg += 1
            if has_fatal:
                total_fatal += 1
            else:
                total_clean += 1
        else:
            total_non_log += 1
        
        results.append({
            'filename': filename,
            'is_dmesg_log': is_dmesg,
            'has_fatal_error': has_fatal,
            'error_types': '; '.join(error_types) if error_types else '',
            'line_count': line_count
        })
    
    # Write CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'is_dmesg_log', 'has_fatal_error', 'error_types', 'line_count'])
        writer.writeheader()
        writer.writerows(results)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"  LABELING SUMMARY")
    print(f"{'='*50}")
    print(f"  Total files scanned:     {len(files)}")
    print(f"  Valid dmesg/boot logs:   {total_dmesg}")
    print(f"    - With fatal errors:   {total_fatal}")
    print(f"    - Clean (no errors):   {total_clean}")
    print(f"  Non-log files (filtered):{total_non_log}")
    print(f"{'='*50}")
    print(f"\nLabels written to: {output_csv}")
    
    # Show error type distribution
    all_errors = {}
    for r in results:
        if r['error_types']:
            for e in r['error_types'].split('; '):
                all_errors[e] = all_errors.get(e, 0) + 1
    
    if all_errors:
        print(f"\nError Type Distribution:")
        for etype, count in sorted(all_errors.items(), key=lambda x: -x[1]):
            print(f"  {etype}: {count} files")
    
    return results

if __name__ == '__main__':
    label_all()
