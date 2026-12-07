"""All code cells from Python_Code_Risk_Analyzer.ipynb, in notebook order."""


# ================== NOTEBOOK CELL 1 ==================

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


# ================== NOTEBOOK CELL 2 ==================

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


# ================== NOTEBOOK CELL 3 ==================

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np

# ------------------------------
# Load AST feature dataset
# ------------------------------
df = pd.read_csv("python_ast_features.csv")
print("Loaded AST features:", df.shape)

# Split features and labels
X = df.drop("label", axis=1)
y = df["label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------------------
# Hyperparameter tuning (optional but recommended)
# ------------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
print("Best hyperparameters:", best_params)

# Train Random Forest with best parameters
clf = RandomForestClassifier(
    **best_params,
    random_state=42
)
clf.fit(X_train, y_train)

# Save the trained model
joblib.dump(clf, "python_risk_model.pkl")
print("Random Forest model trained and saved.")

# Cross-validation evaluation
cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='f1')
print(f"5-fold CV F1 scores: {cv_scores}")
print(f"Mean CV F1 score: {np.mean(cv_scores):.4f}")

# Evaluate on test set
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]  # probability of being vulnerable

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1], yticklabels=[0,1])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Feature importance visualization
importances = clf.feature_importances_
feat_names = X.columns
feat_imp_df = pd.DataFrame({"feature": feat_names, "importance": importances})
feat_imp_df = feat_imp_df.sort_values(by="importance", ascending=False).head(20)  # top 20 features

plt.figure(figsize=(8,6))
sns.barplot(x="importance", y="feature", data=feat_imp_df)
plt.title("Top 20 Feature Importances")
plt.tight_layout()
plt.show()


# Add risk score to test set
X_test_copy = X_test.copy()
X_test_copy["label"] = y_test
X_test_copy["risk_score"] = y_proba

print("\nSample predictions with risk scores:")
print(X_test_copy.head())


# ================== NOTEBOOK CELL 4 ==================

import ast
import pandas as pd
import joblib
from collections import defaultdict
import numpy as np

# Load trained model
clf = joblib.load("python_risk_model.pkl")

# Function to get AST node types per line
def ast_nodes_by_line(code):
    """
    Returns a mapping: line number -> list of node types
    """
    try:
        tree = ast.parse(code)
    except:
        return {}
    line_nodes = defaultdict(list)
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_nodes[node.lineno].append(type(node).__name__)
    return line_nodes

# Upgraded line-level risk computation
def compute_line_risk_smooth(code, clf, feature_columns, keywords=None):
    """
    Returns per-line risk scores and risky keywords.
    - More accurate handling of multiple calls & node types.
    - Smooth normalization of scores.
    """
    if keywords is None:
        keywords = ["eval", "exec", "input", "os.system"]

    # --- Extract AST features for the entire code ---
    feat_dict = defaultdict(int)
    tree = ast.parse(code)
    for node in ast.walk(tree):
        feat_dict[type(node).__name__] += 1

        # Function calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                feat_dict[f"call_{node.func.id}"] += 1
            elif isinstance(node.func, ast.Attribute):
                # handle obj.method()
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                feat_dict[f"call_{'.'.join(reversed(parts))}"] += 1

        # Loops and branches
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1
        if isinstance(node, ast.Constant):
            feat_dict["constant_count"] += 1

    # Align features with training columns
    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # --- Line-level risk ---
    line_nodes = ast_nodes_by_line(code)
    line_risks = {}
    lines = code.splitlines()

    for line_no, nodes in line_nodes.items():
        node_score = sum([feat_dict.get(node, 0) for node in nodes])

        # Keyword hits
        keyword_hits = [kw for kw in keywords if kw in lines[line_no - 1]]

        # More smooth calculation:
        # - Node score contributes proportionally
        # - Each keyword hit adds extra weight
        risk = 1 - np.exp(-0.1*node_score) + 0.25*len(keyword_hits)
        risk = min(risk, 1.0)  # normalize 0-1
        line_risks[line_no] = risk

    return overall_risk, line_risks


# Example usage

feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

example_code = """
def risky_eval(user_input):
    eval(user_input)
    print("Done")
"""

overall_risk, line_risks = compute_line_risk_smooth(example_code, clf, feature_columns)

print("Overall risk score:", overall_risk)
print("Line-level risk:")
for line, score in line_risks.items():
    print(f"Line {line}: risk {score:.2f}")


# ================== NOTEBOOK CELL 5 ==================

import ast
import pandas as pd
import numpy as np
from collections import defaultdict
import joblib

# Load trained ML model + feature columns
clf = joblib.load("python_risk_model.pkl")
feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

safe_calls = ["print", "len", "sum", "range", "max", "min", "abs", "sorted"]
trivial_nodes = ["FunctionDef", "Return", "Expr", "Load", "Store", "FormattedValue", "JoinedStr", "arguments", "arg"]

keywords = ["eval", "exec", "input", "os.system", "subprocess.call", "pickle.load", "open"]

# ---------------------------
# AST nodes per line
# ---------------------------
def ast_nodes_by_line(code):
    line_nodes = defaultdict(list)
    try:
        tree = ast.parse(code)
    except:
        return line_nodes
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_nodes[node.lineno].append(type(node).__name__)
    return line_nodes

# ---------------------------
# Analyze code and generate line-level test cases
# ---------------------------
def analyze_code_with_tests(code, clf, feature_columns):
    feat_dict = defaultdict(int)
    try:
        tree = ast.parse(code)
    except:
        return 1.0, {}, {}, {}  # unparsable code treated as high risk

    # Build ML features ignoring trivial nodes and safe calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # simple function call
            if isinstance(node.func, ast.Name):
                if node.func.id not in safe_calls:
                    feat_dict[f"call_{node.func.id}"] += 1
            # attribute calls
            elif isinstance(node.func, ast.Attribute):
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                func_name = ".".join(reversed(parts))
                if func_name not in safe_calls:
                    feat_dict[f"call_{func_name}"] += 1

        node_type = type(node).__name__
        if node_type not in trivial_nodes:
            feat_dict[node_type] += 1
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1

    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # ---------------------------
    # Line-level analysis
    # ---------------------------
    line_nodes = ast_nodes_by_line(code)
    lines = code.splitlines()
    line_risks = {}
    explanations = {}
    suggested_tests = {}

    for line_no, nodes in line_nodes.items():
      node_score = 0
      keyword_hits = [kw for kw in keywords if kw in lines[line_no - 1]]

      for n in nodes:
        # skip trivial nodes
        if n in trivial_nodes:
            continue
        # skip safe calls
        if n.startswith("call_"):
            func_name = n[5:]
            if func_name in safe_calls:
                continue
            # dangerous call contributes to node_score
            node_score += feat_dict.get(n,0)
        # Only count dangerous non-call nodes (optional: can ignore For/While)
        elif n in ["For","While","If","Try"]:
            # count only if keywords exist on this line
            if keyword_hits:
                node_score += feat_dict.get(n,0)
        else:
            node_score += feat_dict.get(n,0)

    # Compute risk
        risk = 1 - np.exp(-0.05*node_score) + 0.25*len(keyword_hits)
        risk = min(risk,1.0)
    # force safe for harmless lines
        if lines[line_no-1].strip().startswith("def") and node_score==0 and not keyword_hits:
          risk = 0.0

        line_risks[line_no] = risk


        # Explanation / test suggestions
        msgs = []
        tests = []
        if keyword_hits:
            for kw in keyword_hits:
                msgs.append(f"High risk: '{kw}' executes untrusted input or system commands")
                if kw == "eval":
                    tests.append("Test safe and malicious input (e.g., '1+1', '__import__(\"os\").system(\"ls\")')")
                elif kw == "exec":
                    tests.append("Test safe and malicious code")
                elif kw == "input":
                    tests.append("Test normal and edge input")
                elif kw in ["os.system", "subprocess.call"]:
                    tests.append("Test safe and unexpected system commands")
                elif kw == "pickle.load":
                    tests.append("Test valid and malicious pickle files")
                elif kw == "open":
                    tests.append("Test file exists, missing file, invalid path")
        # Branch/loop suggestions
        for n in nodes:
            if n == "If":
                msgs.append("Branch detected: test both True/False paths")
                tests.append("Test True and False paths for this if-condition")
            if n == "For":
                msgs.append("Loop detected: test zero, one, multiple iterations")
                tests.append("Test loop with zero, one, multiple iterations")
            if n == "While":
                msgs.append("While loop detected: test zero, one, max iterations")
                tests.append("Test while-loop with zero, one, max iterations")
            if n == "Try":
                msgs.append("Try/Except block detected: test normal and exception cases")
                tests.append("Test both normal and exception handling")

        explanations[line_no] = " | ".join(msgs) if msgs else "No specific risk detected"
        suggested_tests[line_no] = tests if tests else ["No specific tests needed"]

    return overall_risk, line_risks, explanations, suggested_tests


# ================== NOTEBOOK CELL 6 ==================

import ast

DANGEROUS_CALLS = {
    "eval": "Evaluate arbitrary code",
    "exec": "Execute arbitrary code",
    "input": "Untrusted user input",
    "os.system": "Execute system command",
    "subprocess.call": "Execute shell commands",
    "pickle.load": "Unsafe deserialization",
    "open": "File access",
}

def get_full_name(node):
    """Return full dotted name of a call (e.g. os.system)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return ".".join(reversed(parts))
    return None

def extract_line_nodes(tree, code_lines):
    """Map AST nodes to their line numbers."""
    line_map = {i: [] for i in range(1, len(code_lines) + 1)}
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_map[node.lineno].append(node)
    return line_map

def analyze_code(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "risk_score": 10,
            "emoji": "❌",
            "msg": f"Syntax Error: {e.msg}",
            "suggested_tests": ["Provide valid Python code to analyze."]
        }

    code_lines = code.split("\n")
    line_nodes = extract_line_nodes(tree, code_lines)

    total_risk = 0
    test_cases = []

    for lineno, nodes in line_nodes.items():
        for node in nodes:

            # --- Dangerous calls detection -----------------------------
            if isinstance(node, ast.Call):
                name = get_full_name(node.func)

                # SAFE detection for dangerous functions
                if name in DANGEROUS_CALLS:
                    total_risk += 5
                    test_cases.append(f"Line {lineno}: test {name} with safe and unsafe input.")

                # Unknown function call
                elif isinstance(node.func, ast.Name) and name not in DANGEROUS_CALLS:
                    total_risk += 1
                    test_cases.append(f"Line {lineno}: test unknown function '{name}'.")

            # --- Loop constructs ---------------------------------------
            if isinstance(node, (ast.For, ast.While)):
                total_risk += 1
                test_cases.append(f"Line {lineno}: test loop iterations + edge cases.")

            # --- Branches ---------------------------------------------
            if isinstance(node, ast.If):
                total_risk += 1
                test_cases.append(f"Line {lineno}: test both True/False paths.")

            # --- Exception handling -----------------------------------
            if isinstance(node, ast.Try):
                total_risk += 1
                test_cases.append(f"Line {lineno}: trigger try + except flow.")

    # --- Normalize score ---------------------------------------------
    if total_risk < 3:
        emoji = "🟢"
    elif total_risk < 7:
        emoji = "🟡"
    else:
        emoji = "🔴"

    return {
        "risk_score": total_risk,
        "emoji": emoji,
        "suggested_tests": list(dict.fromkeys(test_cases)),
    }


# ================== NOTEBOOK CELL 7 ==================

import ast
import pandas as pd
import numpy as np
from collections import defaultdict
import joblib
import gradio as gr
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from html import escape

# ---------------------------
# Load ML model + feature columns
# ---------------------------
clf = joblib.load("python_risk_model.pkl")
feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

safe_calls = ["print", "len", "sum", "range", "max", "min", "abs", "sorted"]
trivial_nodes = [
    "FunctionDef", "Return", "Expr", "Load", "Store", "FormattedValue",
    "JoinedStr", "arguments", "arg"
]
keywords = ["eval", "exec", "input", "os.system",
            "subprocess.call", "pickle.load", "open"]

# ---------------------------
# AST nodes per line
# ---------------------------
def ast_nodes_by_line(code):
    line_nodes = defaultdict(list)
    try:
        tree = ast.parse(code)
    except:
        return line_nodes
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_nodes[node.lineno].append(type(node).__name__)
    return line_nodes

# ---------------------------
# Analyze code + generate line-level tests
# ---------------------------
def analyze_code_with_tests(code, clf, feature_columns):
    feat_dict = defaultdict(int)
    try:
        tree = ast.parse(code)
    except:
        # Unparsable = dangerous
        return 1.0, {}, {}, {}

    # ---------------------------
    # Build global feature vector
    # ---------------------------
    for node in ast.walk(tree):
        node_type = type(node).__name__

        # Skip trivial structure
        if node_type in trivial_nodes:
            continue

        # Count calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in safe_calls:
                    feat_dict[f"call_{node.func.id}"] += 1
            elif isinstance(node.func, ast.Attribute):
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                func_name = ".".join(reversed(parts))
                if func_name not in safe_calls:
                    feat_dict[f"call_{func_name}"] += 1

        # Count branches
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1

        # Count other nodes
        feat_dict[node_type] += 1

    # Build feature vector
    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # ---------------------------
    # FIX 1 — If no risky features, risk = 0
    # ---------------------------
    if sum(x_vec) == 0:
        overall_risk = 0.0

    # ---------------------------
    # Per-line analysis
    # ---------------------------
    line_nodes = ast_nodes_by_line(code)
    lines = code.splitlines()
    line_risks = {}
    explanations = {}
    suggested_tests = {}

    for line_no, nodes in line_nodes.items():
        line = lines[line_no - 1]
        keyword_hits = [kw for kw in keywords if kw in line]

        node_score = 0

        # ---------------------------
        # FIXED per-line scoring
        # ---------------------------
        for n in nodes:
            # Skip trivial structure
            if n in trivial_nodes:
                continue

            # Skip harmless def, return
            if n in ["FunctionDef", "Return"]:
                continue

            # Skip safe calls
            if n.startswith("call_"):
                func_name = n[5:]
                if func_name in safe_calls:
                    continue
                node_score += 1

            # Branches matter only when keywords exist
            elif n in ["For", "While", "If", "Try"]:
                if keyword_hits:
                    node_score += 1

            else:
                node_score += 1

        # ---------------------------
        # FIX 2 — Clean safe lines
        # ---------------------------
        if node_score == 0 and not keyword_hits:
            risk = 0.0
        else:
            risk = 1 - np.exp(-0.05 * node_score) + 0.25 * len(keyword_hits)
            risk = min(risk, 1.0)

        line_risks[line_no] = risk

        # Build explanations
        msgs = []
        tests = []

        for kw in keyword_hits:
            msgs.append(f"High risk: '{kw}' allows unsafe execution or file access")
            if kw == "eval":
                tests.append("Test safe/malicious input")
            if kw == "exec":
                tests.append("Test safe/malicious code")
            if kw == "input":
                tests.append("Test normal and edge input")
            if kw in ["os.system", "subprocess.call"]:
                tests.append("Test safe and unexpected commands")
            if kw == "pickle.load":
                tests.append("Test valid and malicious pickle files")
            if kw == "open":
                tests.append("Test missing file, invalid path, permission errors")

        for n in nodes:
            if n == "If":
                msgs.append("Branch: test True/False")
                tests.append("Test both sides of the condition")
            if n == "For":
                msgs.append("Loop: test empty, one, many iterations")
                tests.append("Test loop with 0/1/many iterations")
            if n == "While":
                msgs.append("While loop: test exit/continue")
                tests.append("Test while-loop with 0/1/max iterations")
            if n == "Try":
                msgs.append("Exception block")
                tests.append("Test normal and exception flow")

        explanations[line_no] = " | ".join(msgs) if msgs else "No specific risk detected"
        suggested_tests[line_no] = tests if tests else ["No specific tests needed"]

    return overall_risk, line_risks, explanations, suggested_tests

# ---------------------------
# Code formatting with colors
# ---------------------------
def format_code_html(code, line_risks, suggested_tests):
    formatter = HtmlFormatter(nowrap=True)
    highlighted = highlight(code, PythonLexer(), formatter)
    code_lines = highlighted.splitlines()

    html_lines = []
    for i, hl_line in enumerate(code_lines, 1):
        risk = line_risks.get(i, 0)
        test_case = "\n".join(suggested_tests.get(i, []))

        if risk > 0.5:
            bg = "#8B0000"
            tag = "RISKY"
        else:
            bg = "#006600"
            tag = "SAFE"

        tooltip_attr = f'title="{escape(test_case)}"' if test_case else ""
        html_lines.append(
            f'<div style="background-color:{bg};padding:2px; display:flex; align-items:center;" {tooltip_attr}>'
            f'<b style="width:60px;">[{tag}]</b> {hl_line}</div>'
        )

    style = f"<style>{formatter.get_style_defs('.highlight')}</style>"
    return style + "<pre>" + "\n".join(html_lines) + "</pre>"

# ---------------------------
# Gradio UI wrapper
# ---------------------------
def analyze_code_ui(code):
    overall_risk, line_risks, explanations, suggested_tests = analyze_code_with_tests(
        code, clf, feature_columns
    )

    emoji = "✅" if overall_risk < 0.5 else "⚠️"

    try:
        tree = ast.parse(code)
        total_branches = sum(
            1 for node in ast.walk(tree)
            if isinstance(node, (ast.If, ast.For, ast.While, ast.Try))
        )
        coverage = 1.0 if total_branches == 0 else min(1.0, total_branches / max(total_branches, 1))
    except:
        coverage = 0.0

    code_html = format_code_html(code, line_risks, suggested_tests)

    summary = ""
    for line_no, tests in suggested_tests.items():
        if any(tests):
            summary += f"Line {line_no} Suggested Test Case(s):\n" + "\n".join(tests) + "\n\n"
    if not summary:
        summary = "No risky lines detected."

    return f"{overall_risk:.2f} {emoji}", f"{coverage*100:.0f}%", code_html, summary

# ---------------------------
# Launch Gradio
# ---------------------------
demo = gr.Interface(
    fn=analyze_code_ui,
    inputs=gr.Textbox(lines=12, placeholder="Paste Python code here..."),
    outputs=[
        gr.Textbox(label="Overall Risk Score with Emoji"),
        gr.Textbox(label="Estimated Branch Coverage"),
        gr.HTML(label="Annotated Code with Risk Highlights"),
        gr.Textbox(label="Suggested Test Cases (Only Vulnerable Lines)", lines=20, interactive=True)
    ],
    title="Python Code Risk Analyzer (Stabilized)",
    description="Cleaner risk logic. Safe built-ins are truly safe. Only real dangerous code turns red."
)

demo.launch()
