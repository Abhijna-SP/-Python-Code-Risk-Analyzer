"""Source code exported from notebook cell 1. Run notebook cells in order."""

from datasets import load_dataset
import json
import random
import ast
#load
dataset_name = "s2e-lab/SecurityEval"  # or "DetectVul/Vudenc" from binary colums to datasets with mutliple rows
ds = load_dataset(dataset_name)

print("Dataset loaded. Keys:", ds.keys())

# i need to do
#HuggingFace dataset → filtering → balanced dataset → JSONL dataset


#  Extracting vulnerable Python functions
vuln_samples = []
for rec in ds["train"]:
    code = rec.get("Insecure_code")  # adjust field name if different from checking the dataset
    if not code:
        continue
    try:
        # Check if code parses
        ast.parse(code)
        vuln_samples.append({"code": code, "label": 1})
    except:
        continue

print(f"Vulnerable functions found: {len(vuln_samples)}")


# Add safe functions
safe_funcs = [
    "def add(a, b):\n    return a + b",
    "def multiply(a, b):\n    return a * b",
    "def sum_list(lst):\n    return sum(lst)",
    "def safe_print(msg):\n    print(msg)"
]

safe_samples = []
for _ in range(len(vuln_samples)):
    code = random.choice(safe_funcs)
    safe_samples.append({"code": code, "label": 0})

#  Combine and shuffle
all_samples = vuln_samples + safe_samples
random.shuffle(all_samples)

# Sample up to 1000 entries
subset = all_samples[:1000]


#Save as JSONL

output_file = "python_real_vuln_dataset.jsonl"
with open(output_file, "w") as f:
    for s in subset:
        f.write(json.dumps(s) + "\n")

print(f"Dataset saved to {output_file}. Total samples: {len(subset)}")
