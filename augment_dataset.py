import json
import re
import os

SYSTEM_PROMPT = "You are a precise Magic: The Gathering rules expert. Answer directly and cite rules accurately."

def process_comp_rules(filepath, output_path):
    print(f"Parsing {filepath}...")
    dataset = []
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    # Regex to match MTG Rules (e.g., "100.1.", "100.1a", "704.5.")
    rule_pattern = re.compile(r'^(\d{3}\.\d+[a-z]?\.)\s+(.+)$', re.MULTILINE)
    matches = rule_pattern.findall(content)
    
    for rule_num, rule_text in matches:
        # Generate synthetic Q&A for rule citation
        dataset.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"What is Magic rule {rule_num.strip('.')}"},
                {"role": "assistant", "content": f"According to rule {rule_num} {rule_text.strip()}"}
            ]
        })
        
    print(f"Generated {len(dataset)} synthetic Q&A pairs from Comprehensive Rules.")
    return dataset

def process_commander_rules(filepath):
    print(f"Parsing {filepath}...")
    dataset = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split into sections based on double newlines or headers
    sections = content.split('\n\n')
    for section in sections:
        if not section.strip(): continue
        lines = section.strip().split('\n')
        header = lines[0]
        body = "\n".join(lines[1:])
        
        if body:
            dataset.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Can you explain the {header} rules for Commander?"},
                    {"role": "assistant", "content": f"Certainly. Here are the {header} rules for Commander:\n\n{body}"}
                ]
            })

    print(f"Generated {len(dataset)} synthetic Q&A pairs from Commander Rules.")
    return dataset

def process_bracket_rules(filepath):
    print(f"Parsing {filepath}...")
    dataset = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split into sections based on bracket headers or game changers
    sections = re.split(r'\n(?=BRACKET \d:|THE INITIAL 40|GENERAL RESTRICTIONS)', content)
    for section in sections:
        if not section.strip(): continue
        lines = section.strip().split('\n')
        header = lines[0].strip('= ')
        body = "\n".join(lines[1:]).strip()
        
        if body:
            dataset.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Can you explain the rules for {header} in Commander?"},
                    {"role": "assistant", "content": f"Certainly. Here is the information regarding {header}:\n\n{body}"}
                ]
            })
            
    print(f"Generated {len(dataset)} synthetic Q&A pairs from Commander Bracket Rules.")
    return dataset

if __name__ == "__main__":
    comp_rules_file = "MagicCompRules 20260619.txt"
    cmd_rules_file = "commander rules july 2026.txt"
    bracket_rules_file = "commander_bracket_rules.txt"
    output_file = "data/custom_rules_dataset.jsonl"
    
    os.makedirs("data", exist_ok=True)
    all_data = []
    
    if os.path.exists(comp_rules_file):
        all_data.extend(process_comp_rules(comp_rules_file, output_file))
    
    if os.path.exists(cmd_rules_file):
        all_data.extend(process_commander_rules(cmd_rules_file))
        
    if os.path.exists(bracket_rules_file):
        all_data.extend(process_bracket_rules(bracket_rules_file))
        
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in all_data:
            f.write(json.dumps(entry) + '\n')
            
    print(f"Saved all {len(all_data)} custom Q&A pairs to {output_file}.")
