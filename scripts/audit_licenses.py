#!/usr/bin/env python3
"""Fail-closed zero-GPL/copyleft license auditor for the prismx Cargo workspace."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_RE = re.compile(r"\b(A?GPL|LGPL|SSPL|CPAL|OSL|EUPL)\b", re.IGNORECASE)
ALLOWED_TOKENS = {
    "MIT",
    "APACHE-2.0",
    "APACHE-2.0 WITH LLVM-EXCEPTION",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "ISC",
    "ZLIB",
    "UNICODE-3.0",
    "UNICODE-DFS-2016",
    "CC0-1.0",
    "BSL-1.0",
    "CDLA-PERMISSIVE-2.0",
    "UNLICENSE",
    "0BSD",
}
ALLOWED_LICENSE_FILE_CRATES = {
    # Workspace crates use LICENSE (Prismx Source-Available License 1.0)
    # Checked external permissive exceptions with license-file only can be explicitly allowlisted here.
}


def _split_spdx_branches(expr: str) -> list[list[str]]:
    """Return disjunctive OR branches, treating legacy Cargo '/' as SPDX 'OR'."""
    normalized = expr.replace("/", " OR ")
    or_parts = re.split(r"\s+OR\s+", normalized.strip())
    branches: list[list[str]] = []
    for part in or_parts:
        cleaned = part.replace("(", " ").replace(")", " ")
        and_tokens = [tok.strip() for tok in re.split(r"\s+AND\s+", cleaned) if tok.strip()]
        branches.append(and_tokens)
    return branches


def _normalize_token(tok: str) -> str:
    return " ".join(tok.upper().split())


def _is_branch_permissive(branch: list[str]) -> bool:
    if not branch:
        return False
    for tok in branch:
        if FORBIDDEN_RE.search(tok):
            return False
        if _normalize_token(tok) not in ALLOWED_TOKENS:
            return False
    return True


def audit_metadata(meta: dict) -> list[str]:
    workspace_ids = set(meta.get("workspace_members", []))
    packages = meta.get("packages", [])
    if not packages:
        return ["cargo metadata returned zero packages"]

    errors: list[str] = []
    audited = 0
    for pkg in packages:
        pkg_id = pkg.get("id", "<unknown>")
        name = pkg.get("name", "<unknown>")
        version = pkg.get("version", "<unknown>")
        if pkg_id in workspace_ids:
            continue
        audited += 1
        lic = pkg.get("license")
        lic_file = pkg.get("license_file")
        if not lic:
            if name in ALLOWED_LICENSE_FILE_CRATES and lic_file:
                continue
            errors.append(f"{name}@{version}: missing SPDX license expression (license_file={lic_file!r})")
            continue

        branches = _split_spdx_branches(lic)
        has_permissive_branch = any(_is_branch_permissive(branch) for branch in branches)
        if not has_permissive_branch:
            if FORBIDDEN_RE.search(lic):
                errors.append(f"{name}@{version}: forbidden copyleft license with no permissive OR branch: {lic!r}")
            else:
                errors.append(f"{name}@{version}: unapproved license expression {lic!r}")

    if audited == 0:
        errors.append("zero non-workspace dependencies audited")
    print(f"Audited {audited} non-workspace crates; errors={len(errors)}")
    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Audit Cargo dependencies for zero GPL/copyleft licenses.")
    parser.add_argument(
        "--manifest-path",
        default=str(Path(__file__).resolve().parent.parent / "Cargo.toml"),
        help="Path to workspace Cargo.toml",
    )
    parser.add_argument(
        "--test-manifest",
        default=None,
        help="Optional path to a JSON cargo-metadata payload for negative verification",
    )
    args = parser.parse_args(argv)

    if args.test_manifest:
        meta = json.loads(Path(args.test_manifest).read_text(encoding="utf-8"))
    else:
        proc = subprocess.run(
            ["cargo", "metadata", "--format-version=1", "--manifest-path", args.manifest_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        meta = json.loads(proc.stdout)

    errors = audit_metadata(meta)
    if errors:
        for err in errors:
            print(f"LICENSE AUDIT FAILED: {err}", file=sys.stderr)
        return 1
    print("LICENSE AUDIT PASSED: zero forbidden/unapproved licenses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
