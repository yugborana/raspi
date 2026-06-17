"""
inject_faults.py — Synthetic Fault Injection Engine.

Takes a clean/normal boot log as a base template and programmatically
injects known failure patterns at random positions to generate unlimited
labeled test data with precise ground truth.
"""
import os
import re
import random
import copy

# ============================================================
#  FAULT TEMPLATES — Real-world failure patterns from RPi logs
# ============================================================
FAULT_LIBRARY = {
    "kernel_panic": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] Kernel panic - not syncing: Fatal exception in interrupt",
            "[{ts}] CPU: 0 PID: 0 Comm: swapper/0 Not tainted 6.18.21-v8+",
            "[{ts}] Hardware name: BCM2835",
            "[{ts}] Call trace:",
            "[{ts}]  dump_backtrace+0x0/0x198",
            "[{ts}]  show_stack+0x20/0x30",
            "[{ts}]  dump_stack_lvl+0x64/0x80",
            "[{ts}]  panic+0x178/0x350",
            "[{ts}] ---[ end Kernel panic - not syncing: Fatal exception in interrupt ]---",
        ]
    },
    "null_pointer_deref": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] Unable to handle kernel NULL pointer dereference at virtual address 0000000000000{addr}",
            "[{ts}] Mem abort info:",
            "[{ts}]   ESR = 0x96000004",
            "[{ts}]   EC = 0x25: DABT (current EL), IL = 32 bits",
            "[{ts}] Internal error: Oops: 96000004 [#1] PREEMPT SMP",
            "[{ts}] CPU: {cpu} PID: {pid} Comm: {comm} Not tainted 6.18.21-v8+",
        ]
    },
    "oom_kill": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] {comm} invoked oom-killer: gfp_mask=0x100cca(GFP_HIGHUSER_MOVABLE), order=0, oom_score_adj=0",
            "[{ts}] Out of memory: Kill process {pid} ({comm}) score {score} or sacrifice child",
            "[{ts}] Killed process {pid} ({comm}) total-vm:{vm}kB, anon-rss:{rss}kB, file-rss:0kB, shmem-rss:0kB",
            "[{ts}] oom_reaper: reaped process {pid} ({comm}), now anon-rss:0kB, file-rss:0kB, shmem-rss:0kB",
        ]
    },
    "sd_card_io_error": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] mmc0: timeout waiting for hardware interrupt.",
            "[{ts}] mmc0: sdhci: ============ SDHCI REGISTER DUMP ===========",
            "[{ts}] mmc0: sdhci: Sys addr:  0x00000000 | Version:  0x00001002",
            "[{ts}] blk_update_request: I/O error, dev mmcblk0, sector {sector} op 0x0:(READ) flags 0x80700 phys_seg 1",
            "[{ts}] blk_update_request: I/O error, dev mmcblk0, sector {sector2} op 0x0:(READ) flags 0x0 phys_seg 1",
        ]
    },
    "usb_disconnect": {
        "severity": "WARNING",
        "lines": [
            "[{ts}] usb 1-1: USB disconnect, device number 2",
            "[{ts}] smsc95xx 1-1.1:1.0 eth0: unregister 'smsc95xx' usb-3f980000.usb-1.1, smsc95xx USB 2.0 Ethernet",
            "[{ts}] usb 1-1.1: USB disconnect, device number 3",
        ]
    },
    "ext4_fs_error": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] EXT4-fs error (device mmcblk0p2): ext4_lookup:1855: inode #{ino}: comm {comm}: deleted inode referenced: {ref}",
            "[{ts}] EXT4-fs (mmcblk0p2): previous I/O error to superblock detected",
            "[{ts}] EXT4-fs (mmcblk0p2): Remounting filesystem read-only",
        ]
    },
    "thermal_throttle": {
        "severity": "WARNING",
        "lines": [
            "[{ts}] kernel: sp=180 Vc=3e7 Tp=82.0 Te=0 Av=2 Th=50.0/82.0/85.0",
            "[{ts}] kernel: sp=161 Vc=3e7 Tp=85.5 Te=0 Av=2 Th=50.0/82.0/85.0",
        ]
    },
    "rcu_stall": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] rcu: INFO: rcu_preempt self-detected stall on CPU",
            "[{ts}] rcu:  0-....: (10500 ticks this GP) idle=d56/1/0x4000000000000000 softirq=2835/2835 fqs=5243",
            "[{ts}] rcu: rcu_preempt kridge on stalled CPU",
            "[{ts}]  (t=10501 jiffies g=4957 q=281)",
        ]
    },
    "kernel_bug": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] ------------[ cut here ]------------",
            "[{ts}] kernel BUG at net/core/skbuff.c:102!",
            "[{ts}] Internal error: Oops - BUG: 0 [#1] PREEMPT SMP ARM",
        ]
    },
    "init_killed": {
        "severity": "CRITICAL",
        "lines": [
            "[{ts}] Kernel panic - not syncing: Attempted to kill init! exitcode=0x0000000b",
            "[{ts}] CPU: 0 PID: 1 Comm: init Not tainted 6.18.21-v8+",
            "[{ts}] ---[ end Kernel panic - not syncing: Attempted to kill init! exitcode=0x0000000b ]---",
        ]
    },
}


def parse_kernel_lines(filepath):
    """Extract kernel-phase lines with timestamps from a log file."""
    with open(filepath, 'r', errors='replace') as f:
        lines = f.readlines()
    
    kernel_started = False
    kernel_lines = []
    pattern = re.compile(r'^\[\s*([\d\.]+)\]\s+(.*)')
    
    for line in lines:
        line = line.rstrip('\n')
        if 'Starting kernel ...' in line:
            kernel_started = True
            kernel_lines.append(line)
            continue
        if kernel_started:
            kernel_lines.append(line)
    
    return kernel_lines


def get_last_timestamp(kernel_lines):
    """Find the last timestamp in the kernel lines."""
    pattern = re.compile(r'^\[\s*([\d\.]+)\]')
    last_ts = 0.0
    for line in kernel_lines:
        m = pattern.match(line)
        if m:
            last_ts = float(m.group(1))
    return last_ts


def fill_fault_template(fault_lines, base_ts):
    """Fill in the dynamic variables in a fault template."""
    filled = []
    ts = base_ts
    for line in fault_lines:
        ts += random.uniform(0.001, 0.05)
        filled_line = line.format(
            ts=f"{ts:>10.6f}",
            addr=f"{random.randint(0, 255):03x}",
            cpu=random.randint(0, 3),
            pid=random.randint(100, 9999),
            comm=random.choice(["python3", "node", "bash", "systemd", "kworker/0:1", "init", "sshd"]),
            score=random.randint(200, 1000),
            vm=random.randint(10000, 500000),
            rss=random.randint(1000, 100000),
            sector=random.randint(100000, 9999999),
            sector2=random.randint(100000, 9999999),
            ino=random.randint(100000, 999999),
            ref=random.randint(10000, 99999),
        )
        filled.append(filled_line)
    return filled


def inject_fault(base_log_path, fault_name, output_path):
    """
    Inject a specific fault into a base log file.
    Returns the fault metadata for labeling.
    """
    if fault_name not in FAULT_LIBRARY:
        raise ValueError(f"Unknown fault: {fault_name}. Available: {list(FAULT_LIBRARY.keys())}")
    
    fault = FAULT_LIBRARY[fault_name]
    kernel_lines = parse_kernel_lines(base_log_path)
    
    if len(kernel_lines) < 10:
        raise ValueError("Base log has too few kernel lines for injection.")
    
    # Pick a random injection point (somewhere in the second half of the boot)
    inject_idx = random.randint(len(kernel_lines) // 2, len(kernel_lines) - 1)
    
    # Get the timestamp at the injection point
    pattern = re.compile(r'^\[\s*([\d\.]+)\]')
    base_ts = 0.0
    for line in kernel_lines[:inject_idx + 1]:
        m = pattern.match(line)
        if m:
            base_ts = float(m.group(1))
    
    # Add a timing gap before the fault (simulates system freeze)
    base_ts += random.uniform(2.0, 15.0)
    
    # Fill in the fault template
    fault_lines = fill_fault_template(fault['lines'], base_ts)
    
    # Insert the fault into the log
    modified = kernel_lines[:inject_idx] + fault_lines
    # Don't include lines after the fault for fatal errors (system is dead)
    if fault['severity'] == 'CRITICAL':
        pass  # Log ends at the crash
    else:
        modified += kernel_lines[inject_idx:]
    
    # Write the synthetic log
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(modified) + '\n')
    
    return {
        'fault_name': fault_name,
        'severity': fault['severity'],
        'inject_line': inject_idx,
        'inject_ts': base_ts,
    }


def generate_synthetic_dataset(base_log='logs3_5june.txt', output_dir='synthetic_logs', count_per_fault=3):
    """Generate a full synthetic dataset with all fault types."""
    os.makedirs(output_dir, exist_ok=True)
    
    manifest = []
    file_idx = 0
    
    # Generate faulted logs
    for fault_name in FAULT_LIBRARY:
        for i in range(count_per_fault):
            filename = f"synthetic_{fault_name}_{i}.txt"
            output_path = os.path.join(output_dir, filename)
            
            meta = inject_fault(base_log, fault_name, output_path)
            manifest.append({
                'filename': filename,
                'has_fatal': FAULT_LIBRARY[fault_name]['severity'] == 'CRITICAL',
                'fault_type': fault_name,
                **meta
            })
            file_idx += 1
            print(f"  [{file_idx}] Generated: {filename} ({fault_name})")
    
    # Generate clean logs (copy of base with slight timestamp jitter)
    for i in range(5):
        filename = f"synthetic_clean_{i}.txt"
        output_path = os.path.join(output_dir, filename)
        
        kernel_lines = parse_kernel_lines(base_log)
        pattern = re.compile(r'^\[\s*([\d\.]+)\]')
        
        jittered = []
        for line in kernel_lines:
            m = pattern.match(line)
            if m:
                ts = float(m.group(1))
                jitter = ts * random.uniform(-0.05, 0.05)
                new_ts = max(0, ts + jitter)
                line = re.sub(r'^\[\s*[\d\.]+\]', f'[{new_ts:>10.6f}]', line)
            jittered.append(line)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(jittered) + '\n')
        
        manifest.append({
            'filename': filename,
            'has_fatal': False,
            'fault_type': 'clean',
        })
        file_idx += 1
        print(f"  [{file_idx}] Generated: {filename} (clean)")
    
    # Write manifest
    import csv
    manifest_path = os.path.join(output_dir, 'manifest.csv')
    with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'has_fatal', 'fault_type', 'fault_name', 'severity', 'inject_line', 'inject_ts'])
        writer.writeheader()
        for m in manifest:
            writer.writerow({k: m.get(k, '') for k in writer.fieldnames})
    
    total_fatal = sum(1 for m in manifest if m['has_fatal'])
    total_clean = sum(1 for m in manifest if not m['has_fatal'])
    
    print(f"\n{'='*50}")
    print(f"  SYNTHETIC DATASET GENERATED")
    print(f"{'='*50}")
    print(f"  Total files:  {len(manifest)}")
    print(f"  Fatal logs:   {total_fatal}")
    print(f"  Clean logs:   {total_clean}")
    print(f"  Fault types:  {len(FAULT_LIBRARY)}")
    print(f"  Output dir:   {output_dir}/")
    print(f"  Manifest:     {manifest_path}")
    print(f"{'='*50}")
    
    return manifest


if __name__ == '__main__':
    generate_synthetic_dataset()
