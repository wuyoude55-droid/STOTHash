"""Syntax, portability, sensitive-pattern and size audit of release payload files."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Git administration is not distributed source; all payload files are inspected.
FILES = sorted(p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.relative_to(ROOT).parts)
PATTERNS = {
    "private_project_path": re.compile(r"[dD]:[\\/]+project_time_serise", re.I),
    "private_user_path": re.compile(r"[cC]:[\\/]+Users[\\/]+wuyou", re.I),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "provider_token": re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "credential_assignment": re.compile(r"(?i)(?:api_key|access_token|auth_token|password|secret_key)\s*[:=]\s*['\"][A-Za-z0-9_+/=-]{16,}['\"]"),
}
errors = []
python_count = 0
for path in FILES:
    rel = str(path.relative_to(ROOT))
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        errors.append({"file": rel, "issue": "unexpected non-text payload"})
        continue
    if path.suffix == ".py":
        python_count += 1
        try:
            ast.parse(text, filename=rel)
        except SyntaxError as exc:
            errors.append({"file": rel, "issue": str(exc)})
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            errors.append({"file": rel, "issue": label, "line": text.count("\n", 0, match.start()) + 1})
    if path.stat().st_size >= 5_000_000:
        errors.append({"file": rel, "issue": "file size >= 5 MB"})
    if path.suffix in {".safetensors", ".bin", ".ckpt", ".pth", ".pt", ".pyc"}:
        errors.append({"file": rel, "issue": "weight or bytecode payload"})
total = sum(p.stat().st_size for p in FILES)
if total >= 10_000_000:
    errors.append({"issue": "payload total >= 10 MB"})
largest = max(FILES, key=lambda p: p.stat().st_size)
print(json.dumps({"payload_files": len(FILES), "python_files": python_count,
                  "total_bytes": total, "largest_file": largest.relative_to(ROOT).as_posix(),
                  "largest_bytes": largest.stat().st_size, "issues": errors}, indent=2))
raise SystemExit(bool(errors))
