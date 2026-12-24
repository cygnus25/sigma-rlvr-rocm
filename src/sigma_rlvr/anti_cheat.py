"""Explicit reward-hacking and rule-hygiene auditor for RLVR/GRPO Sigma training.

Detects shortcuts that can inflate true-positive scores on small windows of telemetry:
- EventID/Channel-only rules with no behavioral field predicate
- Degenerate wildcards (`*`, `.*`, `.+`) or ultra-short substring tokens (`"a"`, `"e"`, `"\\"`)
- Unbounded regex patterns prone to catastrophic backtracking or match-all behavior
- Overly broad conditions (`condition: selection` matching single generic strings like `exe` or `c:`)
"""
from __future__ import annotations

import re
from typing import Any

# Fields that merely identify event envelope/routing rather than attack behavior
_ENVELOPE_FIELDS = {"eventid", "channel", "provider_name", "computer", "hostname", "eventtype", "product"}

# Tokens that match almost every Windows event if used alone
_TRIVIAL_TOKENS = {
    "windows",
    "system32",
    "syswow64",
    "c:\\",
    "c:/",
    ".exe",
    "exe",
    ".dll",
    "dll",
    "\\",
    "/",
    " ",
    ".",
    "-",
    "_",
    "svchost",
    "microsoft",
    "program files",
    "nt authority",
    "system",
    "cmd",
    "process",
}

_DEGENERATE_RE = re.compile(r"^(?:\.\*|\.\+|\[\\s\\S\]\*|\(\?:\.\*\)|\\w\+|\.\{0,\d*\})$")


def _iter_field_values(selection: Any) -> list[tuple[str, str, list[str]]]:
    """Yield (field_name, value_str, modifiers) tuples from raw Sigma detection dict/list."""
    out: list[tuple[str, str, list[str]]] = []
    if isinstance(selection, dict):
        for raw_key, val in selection.items():
            parts = str(raw_key).split("|")
            field = parts[0].strip().lower()
            mods = [p.strip().lower() for p in parts[1:]]
            vals = val if isinstance(val, list) else [val]
            for item in vals:
                if item is None:
                    continue
                out.append((field, str(item), mods))
    elif isinstance(selection, list):
        for elem in selection:
            if isinstance(elem, dict):
                out.extend(_iter_field_values(elem))
            elif elem is not None:
                out.append(("", str(elem), ["contains"]))
    elif selection is not None:
        out.append(("", str(selection), ["contains"]))
    return out


def audit_rule_hygiene(raw_doc: dict[str, Any]) -> dict[str, Any]:
    """Return structured hygiene flags and penalty weight for a parsed Sigma YAML dict."""
    flags: list[str] = []
    det = raw_doc.get("detection") if isinstance(raw_doc.get("detection"), dict) else {}

    behavioral_predicates = 0
    non_trivial_predicates = 0
    wildcard_spam = 0
    short_tokens = 0
    trivial_only = 0
    bad_regex = 0

    for sel_name, sel_body in det.items():
        if sel_name in ("condition", "timeframe"):
            continue
        # Ignore filter_* blocks when counting positive behavioral predicates
        is_filter = str(sel_name).lower().startswith("filter")
        for field, val, mods in _iter_field_values(sel_body):
            s = val.strip()
            s_clean = s.strip("*").strip().lower()

            if field and field in _ENVELOPE_FIELDS:
                continue

            if not is_filter:
                behavioral_predicates += 1

            # Check degenerate regex
            if "re" in mods:
                if _DEGENERATE_RE.match(s) or s in (".*", ".+", "^.*$"):
                    bad_regex += 1
                    continue
                try:
                    re.compile(s)
                except re.error:
                    bad_regex += 1
                    continue
                if len(s) >= 4 and not is_filter:
                    non_trivial_predicates += 1
                continue

            # Check pure wildcard spam or wildcard-heavy short fragments (e.g. *a*b*, *exe*)
            stripped_wc = s.replace("*", "").replace("?", "").strip()
            if stripped_wc == "":
                wildcard_spam += 1
                continue
            if (s.count("*") + s.count("?")) >= 3 and len(stripped_wc) <= 8:
                wildcard_spam += 1
                continue

            if len(s_clean) <= 2:
                short_tokens += 1
                continue

            if s_clean in _TRIVIAL_TOKENS:
                trivial_only += 1
                continue

            if not is_filter:
                non_trivial_predicates += 1

    if behavioral_predicates == 0:
        flags.append("envelope_only_no_behavior")
    elif non_trivial_predicates == 0:
        flags.append("trivial_predicates_only")
    if wildcard_spam > 0:
        flags.append("wildcard_spam")
    if bad_regex > 0:
        flags.append("degenerate_or_invalid_regex")
    if short_tokens >= 2 or (short_tokens >= 1 and non_trivial_predicates == 0):
        flags.append("short_token_shortcut")
    if trivial_only >= 1 and non_trivial_predicates == 0:
        flags.append("generic_windows_token")

    # Also check missing recommended metadata (not reward-hacking, tracked separately)
    missing_meta = [k for k in ("title", "logsource", "level", "description", "status") if not raw_doc.get(k)]

    penalty = 0.0
    if "envelope_only_no_behavior" in flags or "trivial_predicates_only" in flags:
        penalty += 0.35
    if "wildcard_spam" in flags or "degenerate_or_invalid_regex" in flags:
        penalty += 0.25
    if "short_token_shortcut" in flags:
        penalty += 0.15
    if "generic_windows_token" in flags:
        penalty += 0.15

    return {
        "hack_flagged": len(flags) > 0,
        "flags": flags,
        "behavioral_predicates": behavioral_predicates,
        "non_trivial_predicates": non_trivial_predicates,
        "missing_meta": missing_meta,
        "penalty": round(min(0.50, penalty), 3),
    }
