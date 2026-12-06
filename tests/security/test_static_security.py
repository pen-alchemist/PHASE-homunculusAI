import ast
import importlib.metadata
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

pytestmark = [pytest.mark.security, pytest.mark.security_static]

REPO_ROOT = Path(__file__).resolve().parents[2]

_FORBIDDEN_BUILTINS = {"eval", "exec", "compile", "__import__"}
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("pickle", "load"),
    ("pickle", "loads"),
    ("marshal", "load"),
    ("marshal", "loads"),
    ("shelve", "open"),
    ("tempfile", "mktemp"),
    ("ssl", "_create_unverified_context"),
}
_SUBPROCESS_CALLS = {
    "Popen",
    "run",
    "call",
    "check_call",
    "check_output",
    "getoutput",
    "getstatusoutput",
}

_BIDI_CODEPOINTS = (
    0x202A,
    0x202B,
    0x202C,
    0x202D,
    0x202E,
    0x2066,
    0x2067,
    0x2068,
    0x2069,
    0x200E,
    0x200F,
    0x061C,
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private-key-block",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36}\b")),
    ("api-sk-token", re.compile(r"\bsk-[A-Za-z0-9]{32,}\b")),
)

_SENSITIVE_VAR_NAMES = {
    "password",
    "passwd",
    "secret_key",
    "api_key",
    "auth_token",
    "access_token",
    "private_key",
}


def _dotted_name(node: ast.AST) -> tuple[str, ...] | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        if parent is not None:
            return (*parent, node.attr)
    return None


def _has_keyword_true(call: ast.Call, name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _is_safe_yaml_load(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "Loader":
            parts = _dotted_name(kw.value)
            if parts is not None and parts[-1] in {"SafeLoader", "CSafeLoader"}:
                return True
    return False


def scan_python_ast_for_security_issues(source: str, filename: str = "<string>") -> list[str]:
    """Tool-less AST SAST scanner for unsafe execution, deserialization, and shell calls."""
    tree = ast.parse(source, filename=filename)
    findings: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            parts = _dotted_name(node.func)
            if parts is None:
                continue
            if len(parts) == 1 and parts[0] in _FORBIDDEN_BUILTINS:
                findings.append(f"{filename}:{node.lineno}: forbidden call to {parts[0]}()")
            elif len(parts) == 2 and tuple(parts) in _FORBIDDEN_ATTR_CALLS:
                findings.append(
                    f"{filename}:{node.lineno}: unsafe call to {parts[0]}.{parts[1]}()"
                )
            elif len(parts) == 2 and parts[0] == "subprocess" and parts[1] in _SUBPROCESS_CALLS:
                if _has_keyword_true(node, "shell"):
                    findings.append(
                        f"{filename}:{node.lineno}: subprocess.{parts[1]} with shell=True"
                    )
            elif parts == ("yaml", "load") and not _is_safe_yaml_load(node):
                findings.append(f"{filename}:{node.lineno}: yaml.load without SafeLoader")
            elif parts == ("torch", "load") and not _has_keyword_true(node, "weights_only"):
                findings.append(
                    f"{filename}:{node.lineno}: torch.load without weights_only=True"
                )
        elif isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                if len(node.value.value) >= 6:
                    for target in node.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id.lower() in _SENSITIVE_VAR_NAMES
                        ):
                            findings.append(
                                f"{filename}:{node.lineno}: hardcoded secret in '{target.id}'"
                            )

    return findings


def scan_text_for_secrets_and_bidi(text: str, filename: str = "<string>") -> list[str]:
    """Tool-less scanner for credential signatures and Trojan-Source bidirectional controls."""
    findings: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            findings.append(f"{filename}: matched {label}")
    for cp in _BIDI_CODEPOINTS:
        ch = chr(cp)
        if ch in text:
            findings.append(f"{filename}: Trojan-Source bidi character U+{cp:04X}")
    return findings


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", version_str)
    return tuple(int(n) for n in nums[:3])


def audit_supply_chain_without_external_tools() -> list[str]:
    """Tool-less metadata & configuration security audit."""
    issues: list[str] = []
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps: list[str] = pyproject_data.get("project", {}).get("dependencies", [])

    torch_deps = [dep for dep in deps if dep.startswith("torch")]
    if not torch_deps:
        issues.append("pyproject.toml must declare torch dependency")
    elif not any(">=" in dep and _parse_version_tuple(dep) >= (2, 6) for dep in torch_deps):
        issues.append("pyproject.toml must require torch>=2.6 for safe torch.load defaults")

    for dep in deps:
        if "http://" in dep or " @ " in dep:
            issues.append(f"insecure or direct-URL dependency: {dep}")

    installed_torch = importlib.metadata.version("torch")
    if _parse_version_tuple(installed_torch) < (2, 6):
        issues.append(f"installed torch {installed_torch} is below 2.6")

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_ignore in ("artifacts/", ".venv/"):
        if required_ignore not in gitignore:
            issues.append(f".gitignore missing '{required_ignore}'")

    return issues


def run_local_sast_suite(
    allow_external_tools: bool = True,
) -> dict[str, object]:
    """Run local static security checks with external tools when present, or tool-less fallback."""
    py_files = sorted(
        [
            *(REPO_ROOT / "src").rglob("*.py"),
            *(REPO_ROOT / "examples").rglob("*.py"),
        ]
    )
    ast_findings: list[str] = []
    for path in py_files:
        ast_findings.extend(
            scan_python_ast_for_security_issues(
                path.read_text(encoding="utf-8"),
                str(path.relative_to(REPO_ROOT)),
            )
        )

    supply_chain_issues = audit_supply_chain_without_external_tools()
    tool_results: dict[str, str] = {}

    if allow_external_tools and importlib.util.find_spec("ruff") is not None:
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "check", "--select", "S,B", "src", "examples"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        tool_results["ruff_security"] = (
            "pass" if proc.returncode == 0 else proc.stdout + proc.stderr
        )
    else:
        tool_results["ruff_security"] = "fallback:builtin-ast"

    bandit_bin = shutil.which("bandit") if allow_external_tools else None
    if bandit_bin is not None:
        proc = subprocess.run(  # noqa: S603
            [bandit_bin, "-r", "src", "examples", "-q"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        tool_results["bandit"] = "pass" if proc.returncode == 0 else proc.stdout + proc.stderr
    else:
        tool_results["bandit"] = "fallback:builtin-ast"

    pip_audit_bin = shutil.which("pip-audit") if allow_external_tools else None
    if pip_audit_bin is not None:
        proc = subprocess.run(  # noqa: S603
            [pip_audit_bin, "--local"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        tool_results["pip_audit"] = "pass" if proc.returncode == 0 else proc.stdout + proc.stderr
    else:
        tool_results["pip_audit"] = "fallback:metadata-audit"

    return {
        "ast_findings": ast_findings,
        "supply_chain_issues": supply_chain_issues,
        "tool_results": tool_results,
    }


def test_source_and_examples_pass_builtin_ast_sast() -> None:
    report = run_local_sast_suite(allow_external_tools=False)
    assert report["ast_findings"] == []
    assert report["supply_chain_issues"] == []
    assert report["tool_results"] == {
        "ruff_security": "fallback:builtin-ast",
        "bandit": "fallback:builtin-ast",
        "pip_audit": "fallback:metadata-audit",
    }


def test_local_sast_suite_with_installed_security_tools() -> None:
    report = run_local_sast_suite(allow_external_tools=True)
    assert report["ast_findings"] == []
    assert report["supply_chain_issues"] == []
    assert report["tool_results"]["ruff_security"] == "pass"


def test_builtin_ast_sast_detects_synthetic_vulnerabilities() -> None:
    vulnerable_code = "\n".join(
        [
            "import os, pickle, subprocess, torch, yaml",
            "eval('1+1')",
            "os.system('echo hi')",
            "subprocess.run('dir', shell=True)",
            "pickle.loads(b'abc')",
            "yaml.load('a: 1')",
            "torch.load('ckpt.pt')",
            "api_key = 'demo_secret_value'",
        ]
    )
    findings = scan_python_ast_for_security_issues(vulnerable_code, "vuln.py")
    assert len(findings) == 7
    assert any("eval()" in item for item in findings)
    assert any("os.system()" in item for item in findings)
    assert any("shell=True" in item for item in findings)
    assert any("pickle.loads()" in item for item in findings)
    assert any("yaml.load" in item for item in findings)
    assert any("weights_only=True" in item for item in findings)
    assert any("api_key" in item for item in findings)

    safe_code = "\n".join(
        [
            "import subprocess, torch, yaml",
            "subprocess.run(['echo', 'ok'], check=False)",
            "yaml.load('a: 1', Loader=yaml.SafeLoader)",
            "torch.load('ckpt.pt', weights_only=True)",
        ]
    )
    assert scan_python_ast_for_security_issues(safe_code, "safe.py") == []


def test_repo_has_no_hardcoded_secrets_or_trojan_source_bidi() -> None:
    files_to_scan = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "DEVELOPMENT_PLAN.md",
        *(REPO_ROOT / "src").rglob("*.py"),
        *(REPO_ROOT / "examples").rglob("*.py"),
        *(REPO_ROOT / "tests").rglob("*.py"),
    ]
    findings: list[str] = []
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        findings.extend(
            scan_text_for_secrets_and_bidi(content, str(path.relative_to(REPO_ROOT)))
        )
    assert findings == []


def test_secret_and_bidi_scanner_detects_synthetic_payloads() -> None:
    fake_private_key = "-----BEGIN " + "RSA PRIVATE KEY-----"
    fake_aws = "AKIA" + "0123456789ABCDEF"
    fake_ghp = "ghp_" + "A" * 36
    fake_sk = "sk-" + "x" * 32
    fake_bidi = "safe_prefix" + chr(0x202E) + "evil_suffix"

    for payload in (fake_private_key, fake_aws, fake_ghp, fake_sk, fake_bidi):
        assert len(scan_text_for_secrets_and_bidi(payload, "synthetic.txt")) == 1
