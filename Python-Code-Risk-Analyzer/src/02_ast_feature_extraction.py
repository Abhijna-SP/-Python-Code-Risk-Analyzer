"""Source code exported from notebook cell 2. Run notebook cells in order."""

import ast
import pandas as pd
import json
from collections import Counter
from tqdm import tqdm

# --------------------------------------------------------
# Load JSONL dataset
# --------------------------------------------------------
dataset_file = "python_real_vuln_dataset.jsonl"
samples = []
with open(dataset_file, "r") as f:
    for line in f:
        samples.append(json.loads(line))

print(f"Loaded {len(samples)} samples.")


# --------------------------------------------------------
# Enhanced AST feature extractor
# --------------------------------------------------------
def extract_ast_features(code):
    """
    Extract richer AST-based features:
    - Node type counts
    - Function call counts
    - Loops/branches counts
    - Constants
    - Import statements
    - Function definitions
    """
    try:
        tree = ast.parse(code)
    except Exception:
        return None  # skip unparsable code

    features = Counter()

    for node in ast.walk(tree):
        # Count node types
        features[type(node).__name__] += 1

        # Count function calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                features[f"call_{node.func.id}"] += 1
            elif isinstance(node.func, ast.Attribute):
                # handle method calls like obj.method()
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                features[f"call_{'.'.join(reversed(parts))}"] += 1

        # Count loops
        if isinstance(node, ast.For):
            features["for_count"] += 1
        if isinstance(node, ast.While):
            features["while_count"] += 1

        # Count branches
        if isinstance(node, ast.If):
            features["if_count"] += 1
        if isinstance(node, ast.Try):
            features["try_count"] += 1

        # Count constants
        if isinstance(node, ast.Constant):
            features["constant_count"] += 1
            # Optionally, categorize constants
            val = node.value
            if isinstance(val, str):
                features["str_const_count"] += 1
            elif isinstance(val, (int, float, complex)):
                features["num_const_count"] += 1
            elif isinstance(val, bool):
                features["bool_const_count"] += 1
            elif val is None:
                features["none_const_count"] += 1

        # Count function definitions
        if isinstance(node, ast.FunctionDef):
            features["function_def_count"] += 1

        # Count imports
        if isinstance(node, ast.Import):
            features["import_count"] += 1
        if isinstance(node, ast.ImportFrom):
            features["import_from_count"] += 1

    return features


# --------------------------------------------------------
# Extract features for all samples
# --------------------------------------------------------
feature_list = []
labels = []

for sample in tqdm(samples, desc="Extracting AST features"):
    code = sample["code"]
    feat = extract_ast_features(code)
    if feat:
        feature_list.append(feat)
        labels.append(sample["label"])

# Convert features to DataFrame
df_features = pd.DataFrame(feature_list).fillna(0)
df_features["label"] = labels

print("AST features DataFrame shape:", df_features.shape)
print(df_features.head())

# Save features for ML
df_features.to_csv("python_ast_features.csv", index=False)
print("Saved AST features to python_ast_features.csv")
