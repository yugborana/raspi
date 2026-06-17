import requests
import json
import os
import subprocess

def fetch_and_test():
    os.makedirs('new_tests', exist_ok=True)
    
    queries = [
        "repo:raspberrypi/linux \"Bad mode in Error handler\" state:closed",
        "repo:raspberrypi/linux \"BUG: unable to handle kernel\" state:closed"
    ]
    
    for q in queries:
        print(f"\n--- Searching for: {q} ---")
        url = f"https://api.github.com/search/issues?q={requests.utils.quote(q)}&per_page=5"
        headers = {'Accept': 'application/vnd.github.v3+json'}
        response = requests.get(url, headers=headers)
        
        if response.status_code != 200:
            print(f"Failed to fetch: {response.status_code}")
            continue
            
        data = response.json()
        if not data.get('items'):
            print("No items found.")
            continue
            
        issue = None
        for item in data['items']:
            if item.get('body') and ("bad mode" in item['body'].lower() or "unable to handle kernel" in item['body'].lower()):
                issue = item
                break
                
        if not issue:
            print("Could not find a valid body.")
            continue
            
        issue_number = issue['number']
        issue_url = issue['html_url']
        body = issue['body']
        
        log_text = ""
        in_block = False
        for line in body.split('\n'):
            if line.startswith('```'):
                in_block = not in_block
                continue
            if in_block or '[' in line: 
                log_text += line + '\n'
                
        if len(log_text.strip()) < 50:
            log_text = body 
            
        filepath = f"new_tests/github_issue_{issue_number}_crash.txt"
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(log_text)
            
        print(f"Downloaded new log from {issue_url}")
        
        # Run the detector
        cmd = ["python", "detect.py", filepath, "--ai", "--report", f"new_tests/report_{issue_number}"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        print(result.stdout)
        if result.stderr:
            print("ERRORS:")
            print(result.stderr)

if __name__ == '__main__':
    fetch_and_test()
