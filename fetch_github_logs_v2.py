"""
fetch_github_logs_v2.py — Expanded GitHub log scraper.

Targets multiple repositories and diverse search queries to gather
a much larger and more varied dataset of kernel/boot failure logs.
"""
import urllib.request
import urllib.error
import json
import re
import os
import time

# Expanded search queries across multiple repos and error types
QUERIES = [
    # Raspberry Pi Linux kernel repo — different error categories
    "repo:raspberrypi/linux+dmesg+kernel+panic+is:closed",
    "repo:raspberrypi/linux+dmesg+oops+is:closed",
    "repo:raspberrypi/linux+dmesg+segfault+is:closed",
    "repo:raspberrypi/linux+dmesg+hang+freeze+is:closed",
    "repo:raspberrypi/linux+dmesg+mmc+error+is:closed",
    "repo:raspberrypi/linux+dmesg+usb+error+is:closed",
    "repo:raspberrypi/linux+dmesg+i2c+spi+error+is:closed",
    "repo:raspberrypi/linux+dmesg+out+of+memory+is:closed",
    "repo:raspberrypi/linux+boot+fail+kernel+is:closed",
    "repo:raspberrypi/linux+null+pointer+dereference+is:closed",
    "repo:raspberrypi/linux+rcu+stall+is:closed",
    "repo:raspberrypi/linux+kernel+BUG+is:closed",
    "repo:raspberrypi/linux+ext4+error+is:closed",
    "repo:raspberrypi/linux+thermal+throttle+is:closed",
    
    # Raspberry Pi firmware repo
    "repo:raspberrypi/firmware+dmesg+error+is:closed",
    "repo:raspberrypi/firmware+boot+fail+is:closed",
    "repo:raspberrypi/firmware+kernel+panic+is:closed",
    "repo:raspberrypi/firmware+hang+freeze+is:closed",
    
    # Raspberry Pi tools/config
    "repo:raspberrypi/rpi-eeprom+boot+error+is:closed",
    
    # Upstream Linux kernel — RPi related
    "repo:torvalds/linux+raspberry+kernel+panic+is:closed",
    "repo:torvalds/linux+bcm2835+error+is:closed",
    "repo:torvalds/linux+bcm2711+error+is:closed",
    
    # Buildroot / Yocto for embedded Linux boot logs
    "repo:buildroot/buildroot+raspberry+boot+error+is:closed",
    
    # U-Boot bootloader
    "repo:u-boot/u-boot+raspberry+error+is:closed",
    "repo:u-boot/u-boot+mmc+fail+is:closed",
    
    # General embedded Linux boot issues
    "raspberry+pi+kernel+panic+dmesg+in:body+is:issue+is:closed",
    "raspberry+pi+boot+log+error+kernel+in:body+is:issue+is:closed",
    "raspberry+pi+oops+BUG+dmesg+in:body+is:issue+is:closed",
]

def fetch_expanded_logs():
    output_dir = 'downloaded_logs'
    os.makedirs(output_dir, exist_ok=True)
    
    # Track what we already have
    existing = set(os.listdir(output_dir))
    total_new = 0
    total_skipped = 0
    
    print(f"Starting expanded GitHub log scraping...")
    print(f"Existing files: {len(existing)}")
    print(f"Queries to run: {len(QUERIES)}\n")
    
    for q_idx, query in enumerate(QUERIES):
        print(f"[{q_idx+1}/{len(QUERIES)}] Query: {query[:70]}...")
        
        for page in range(1, 4):  # 3 pages per query
            url = f"https://api.github.com/search/issues?q={query}&per_page=100&page={page}"
            
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
            
            try:
                with urllib.request.urlopen(req) as response:
                    data = json.loads(response.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 403:
                    print(f"  [!] Rate limit hit. Waiting 60s...")
                    time.sleep(60)
                    # Retry once
                    try:
                        with urllib.request.urlopen(req) as response:
                            data = json.loads(response.read().decode())
                    except:
                        print(f"  [!] Still rate limited. Skipping query.")
                        break
                elif e.code == 422:
                    print(f"  [!] Query too complex, skipping.")
                    break
                else:
                    print(f"  [!] HTTP {e.code}, skipping.")
                    break
            except Exception as e:
                print(f"  [!] Error: {e}")
                break
            
            items = data.get('items', [])
            if not items:
                break
            
            page_new = 0
            for item in items:
                issue_number = item['number']
                body = item.get('body', '')
                if not body:
                    continue
                
                # Extract code blocks
                code_blocks = re.findall(r'```.*?\n(.*?)\n```', body, re.DOTALL)
                
                for i, block in enumerate(code_blocks):
                    # Heuristic for kernel/boot logs
                    is_log = False
                    if re.search(r'\[\s*[\d\.]+\]', block):  # dmesg timestamp
                        is_log = True
                    if 'kernel panic' in block.lower() or 'oops' in block.lower():
                        is_log = True
                    if 'u-boot' in block.lower() or 'starting kernel' in block.lower():
                        is_log = True
                    if re.search(r'[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+.*kernel', block):  # syslog
                        is_log = True
                    
                    if is_log and len(block.split('\n')) > 3:
                        filename = f"github_issue_{issue_number}_log{i}.txt"
                        filepath = os.path.join(output_dir, filename)
                        
                        if filename in existing:
                            total_skipped += 1
                            continue
                        
                        with open(filepath, 'w', encoding='utf-8', errors='ignore') as f:
                            f.write(block)
                        
                        existing.add(filename)
                        total_new += 1
                        page_new += 1
            
            print(f"  Page {page}: {len(items)} issues, {page_new} new logs")
            
            # Respect rate limit (10 req/min for unauthenticated)
            time.sleep(7)
        
        # Short break between queries
        time.sleep(2)
    
    print(f"\n{'='*50}")
    print(f"  SCRAPING COMPLETE")
    print(f"{'='*50}")
    print(f"  New logs downloaded:  {total_new}")
    print(f"  Duplicates skipped:   {total_skipped}")
    print(f"  Total in directory:   {len(os.listdir(output_dir))}")
    print(f"{'='*50}")


if __name__ == '__main__':
    fetch_expanded_logs()
