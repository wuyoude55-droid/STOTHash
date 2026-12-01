"""Validate documented script arguments against their actual argparse declarations.

Defaults requiring model imports are replaced with None; no training is executed.
"""
import argparse
import ast
import shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser_for(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    namespace = {"argparse": argparse, "Path": Path, "__doc__": ast.get_docstring(tree)}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        statements = []
        for node in function.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                    if call.func.value.id == "argparse" and call.func.attr == "ArgumentParser":
                        statements.append(ast.Assign(targets=node.targets, value=ast.Call(
                            func=call.func, args=[], keywords=[])))
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                    if call.func.value.id == "parser" and call.func.attr in {"add_argument", "set_defaults"}:
                        for keyword in call.keywords:
                            if keyword.arg == "default":
                                keyword.value = ast.Constant(None)
                        statements.append(node)
        if statements:
            extracted = ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[]))
            exec(compile(extracted, str(path), "exec"), namespace)
            return namespace["parser"]
    raise RuntimeError(f"No argparse parser found: {path}")


count = 0
for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
    if not line.startswith("python "):
        continue
    command = shlex.split(line)[1:]
    if command and command[0] == "-B":
        command.pop(0)
    if not command or command[0] == "-m":
        continue
    path = ROOT / command[0]
    if path.suffix != ".py" or not path.is_file():
        raise RuntimeError(f"Documented script is missing: {command[0]}")
    if command[1:]:
        parser_for(path).parse_args(command[1:])
        count += 1
        print("PASS", command[0])
print(f"Validated {count} documented CLI invocations (parser checks only)")
