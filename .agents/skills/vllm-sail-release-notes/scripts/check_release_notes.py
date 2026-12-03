# SPDX-License-Identifier: Apache-2.0
"""Preflight gate for vLLM SAIL Release Notes drafts and final releases."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SIGN_OFF_PATTERNS = (
    re.compile(r"\[NEED SIGN-OFF[^\]]*\]", re.I),
    re.compile(r"\[TBD[^\]]*\]", re.I),
)

TEMPLATE_PLACEHOLDER_RE = re.compile(
    r"<(?:TAG|PREV_TAG|UPSTREAM_RELEASE|UPSTREAM_SHA(?:_SHORT)?|SAIL_SHA|"
    r"OS_VERSION|PYTHON_VERSION|RUNTIME_VERSION|TORCH_VERSION|SDK_VERSION|"
    r"VLLM_WHEEL_FILE|SAIL_WHEEL_FILE|PR_COUNT)>"
)

FORBIDDEN_TERM_PATTERNS = (
    ("compute-capability phrasing", re.compile(r"\bcompute\s+capability\b", re.I)),
    ("CC 8.0 / 8.9 shorthand", re.compile(r"\bcc\s*8\.[09]\b", re.I)),
)

SANITIZATION_PATTERNS = (
    (
        "RFC1918 private IP address",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "loopback URL",
        re.compile(r"https?://(?:127\.0\.0\.1|localhost)(?::\d+)?", re.I),
    ),
    (
        "private filesystem mount path",
        re.compile(
            r"(?<![A-Za-z0-9_])/(?:nas_[A-Za-z0-9_-]+|ppusw|mnt|home/[A-Za-z0-9_-]+)/"
        ),
    ),
    (
        "potential secret or token",
        re.compile(r"\b(?:ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_]{16,}\b"),
    ),
)

REQUIRED_SECTION_CHECKS = (
    (
        "Breaking Changes / Upgrade Actions",
        re.compile(r"^##\s+.*(?:Breaking|Upgrade)", re.M | re.I),
    ),
    ("Installation & Compatibility", re.compile(r"^##\s+.*Install", re.M | re.I)),
    ("Model & Hardware Support", re.compile(r"^##\s+.*Model", re.M | re.I)),
    (
        "Full Changelog",
        re.compile(r"^##\s+.*(?:Full Changelog|Changelog)", re.M | re.I),
    ),
)

SDK_MENTION_RE = re.compile(r"SAIL\s+SDK\s+(\d+\.\d+\.\d+)", re.I)


def find_line_hits(text: str, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in pattern.finditer(line):
            hits.append((lineno, match.group(0)))
    return hits


def check_manifest(text: str, manifest_path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    tag = data.get("tag", "")
    if tag and tag not in text:
        errors.append(f"Manifest tag `{tag}` not found in release notes.")

    vllm_sha = (data.get("commits") or {}).get("vllm", "")
    if vllm_sha and vllm_sha[:12] not in text:
        errors.append(
            f"Manifest upstream vLLM commit `{vllm_sha}` not found in release notes."
        )

    for pkg, info in sorted((data.get("wheels") or {}).items()):
        whl = info.get("file", "")
        if whl and whl not in text:
            errors.append(
                f"Manifest wheel `{pkg}` (`{whl}`) not found in release notes."
            )

    cfg = data.get("configuration") or {}
    torch_ver = cfg.get("torch_version", "")
    if torch_ver and torch_ver not in text:
        errors.append(
            f"Manifest SAIL PyTorch version `{torch_ver}` not found in release notes."
        )

    sdk_ver = cfg.get("sdk_version", "")
    mentioned_sdks = sorted(set(SDK_MENTION_RE.findall(text)))
    if sdk_ver and sdk_ver not in text:
        errors.append(
            f"Manifest build SDK version `{sdk_ver}` is not mentioned in release notes "
            f"(mentioned SAIL SDK versions: {mentioned_sdks or ['none']})."
        )
    elif sdk_ver and any(ver != sdk_ver for ver in mentioned_sdks):
        warnings.append(
            f"Release notes mention SAIL SDK {mentioned_sdks} while release-manifest.json "
            f"records build sdk_version `{sdk_ver}`; ensure build vs. runtime SDK is stated clearly."
        )
    return errors, warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "notes_file", type=Path, help="Path to Release Notes Markdown file"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional release-manifest.json for L0 consistency checks",
    )
    parser.add_argument(
        "--mode",
        choices=("draft", "final"),
        default="final",
        help="draft reports open sign-offs as warnings; final fails if any remain",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    text = args.notes_file.read_text(encoding="utf-8")

    errors: list[str] = []
    warnings: list[str] = []
    signoff_hits: list[tuple[int, str]] = []

    for pat in SIGN_OFF_PATTERNS:
        signoff_hits.extend(find_line_hits(text, pat))
    if signoff_hits:
        summary = f"Found {len(signoff_hits)} unresolved sign-off/TBD marker(s)."
        if args.mode == "final":
            errors.append(summary)
        else:
            warnings.append(summary)

    for lineno, token in find_line_hits(text, TEMPLATE_PLACEHOLDER_RE):
        errors.append(f"Line {lineno}: unreplaced template placeholder `{token}`.")

    for label, pat in FORBIDDEN_TERM_PATTERNS:
        for lineno, hit in find_line_hits(text, pat):
            errors.append(f"Line {lineno}: forbidden terminology ({label}): `{hit}`.")

    for label, pat in SANITIZATION_PATTERNS:
        for lineno, hit in find_line_hits(text, pat):
            errors.append(f"Line {lineno}: sanitization risk ({label}): `{hit}`.")

    for sec_name, pat in REQUIRED_SECTION_CHECKS:
        if not pat.search(text):
            errors.append(f"Missing required section heading: {sec_name}.")

    if "Zhenwu M890" not in text or "Zhenwu 810E" not in text:
        warnings.append("Expected both `Zhenwu M890` and `Zhenwu 810E` to be covered.")

    if args.manifest is not None:
        m_err, m_warn = check_manifest(text, args.manifest)
        errors.extend(m_err)
        warnings.extend(m_warn)

    print(f"Checked: {args.notes_file} (mode={args.mode})")
    if signoff_hits:
        print(f"\nOpen sign-off / TBD markers ({len(signoff_hits)}):")
        for lineno, hit in signoff_hits:
            print(f"  - L{lineno}: {hit}")
    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for msg in warnings:
            print(f"  - {msg}")
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for msg in errors:
            print(f"  - {msg}")
        return 1

    print("\nPASS: All release-notes preflight checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
