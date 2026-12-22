"""Real pySigma parser, SQLite backend compiler, structured event matcher, and RLVR reward engine.

Fixes `soc-realdata-rocm`'s `0.0%` SigmaHQ baseline gap:
- Parses every rule strictly with `sigma.rule.SigmaRule.from_yaml`.
- Verifies real SIEM compilation via `pysigma-backend-sqlite` (`sqliteBackend`).
- Evaluates detection items directly against structured Windows JSON fields
  (Sysmon, Security, PowerShell, and WFP 5156 normalized aliases), respecting
  `logsource` category/service scoping and Sigma modifiers.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import yaml

from .anti_cheat import audit_rule_hygiene
from .schema import EVENTID_TO_LOGSOURCE

try:
    from sigma.backends.sqlite import sqliteBackend
    from sigma.exceptions import SigmaError
    from sigma.rule import SigmaRule
    from sigma.types import (
        SigmaBool,
        SigmaCIDRExpression,
        SigmaCompareExpression,
        SigmaExists,
        SigmaNull,
        SigmaNumber,
        SigmaRegularExpression,
        SigmaString,
        SpecialChars,
    )

    _PYSIGMA_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PYSIGMA_AVAILABLE = False
    SigmaError = Exception  # type: ignore[misc,assignment]


_YAML_BLOCK_RE = re.compile(r"```(?:ya?ml|sigma)?\s*\n(.*?)```", flags=re.S | re.I)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)

# Lazy singleton SQLite backend for fast repeated compilation checks during GRPO
_SQLITE_BACKEND: Any = None


def _get_sqlite_backend() -> Any:
    global _SQLITE_BACKEND
    if _SQLITE_BACKEND is None:
        _SQLITE_BACKEND = sqliteBackend()
    return _SQLITE_BACKEND


def extract_yaml(raw: str) -> str:
    """Strip optional `<think>` blocks and markdown code fences from an LLM completion."""
    text = _THINK_RE.sub("", raw or "").strip()
    m = _YAML_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    # If the model added a short lead-in line before `title:`, slice from `title:`
    m2 = re.search(r"^(?:title\s*:|id\s*:|logsource\s*:)", text, flags=re.M)
    if m2 and m2.start() > 0:
        return text[m2.start() :].strip()
    return text


def _sigma_string_to_regex(s: Any, *, cased: bool = False) -> re.Pattern[str]:
    """Convert a pySigma `SigmaString` (preserving escaped literals & wildcards) to regex."""
    parts: list[str] = []
    for part in s.s:
        if isinstance(part, str):
            parts.append(re.escape(part))
        elif part == SpecialChars.WILDCARD_MULTI:
            parts.append(".*")
        elif part == SpecialChars.WILDCARD_SINGLE:
            parts.append(".")
        else:
            parts.append(re.escape(str(part)))
    pattern = "^" + "".join(parts) + "$"
    flags = re.S | (0 if cased else re.I)
    return re.compile(pattern, flags=flags)


def _match_value(event_val: Any, target: Any, *, cased: bool = False) -> bool:
    """Match a single event field value against a typed pySigma value node."""
    if isinstance(target, SigmaNull):
        return event_val is None or str(event_val).strip() == ""
    if event_val is None:
        return False

    if isinstance(target, SigmaBool):
        if isinstance(event_val, bool):
            return event_val is target.boolean
        return str(event_val).strip().lower() == str(target.boolean).lower()

    if isinstance(target, SigmaNumber):
        try:
            return float(str(event_val).strip()) == float(target.number)
        except ValueError:
            return str(event_val).strip() == str(target.number)

    if isinstance(target, SigmaCompareExpression):
        try:
            lhs = float(str(event_val).strip())
            rhs = float(target.number.number)
        except ValueError:
            return False
        op = target.op
        name = getattr(op, "name", str(op)).upper()
        if "LT" in name and "E" in name:
            return lhs <= rhs
        if "GT" in name and "E" in name:
            return lhs >= rhs
        if "LT" in name:
            return lhs < rhs
        if "GT" in name:
            return lhs > rhs
        return False

    if isinstance(target, SigmaCIDRExpression):
        try:
            net = ipaddress.ip_network(str(target.cidr), strict=False)
            addr = ipaddress.ip_address(str(event_val).strip())
            return addr in net
        except ValueError:
            return False

    if isinstance(target, SigmaRegularExpression):
        flags = re.S if "s" in str(target.flag_s if hasattr(target, "flag_s") else "") else 0
        if not cased:
            flags |= re.I
        try:
            return re.search(str(target.regexp), str(event_val), flags=flags) is not None
        except re.error:
            return False

    if isinstance(target, SigmaString):
        rx = _sigma_string_to_regex(target, cased=cased)
        return rx.match(str(event_val)) is not None

    # Fallback plain comparison
    hay = str(event_val) if cased else str(event_val).lower()
    ndl = str(target) if cased else str(target).lower()
    return hay == ndl


def _get_cased_flag(cond: Any) -> bool:
    """Check whether a pySigma expression node originated from a `|cased` modifier."""
    parent = getattr(cond, "parent", None)
    mods = getattr(parent, "modifiers", None) or []
    return any("cased" in m.__name__.lower() for m in mods)


def _eval_condition_ast(cond: Any, event: dict[str, Any], event_ci: dict[str, Any], all_vals: list[str]) -> bool:
    """Evaluate a fully-parsed pySigma 2.x condition tree directly against an event dict.

    `SigmaCondition.parse()` expands identifiers, selectors (`1 of selection*`, `all of them`),
    `contains`/`startswith`/`endswith`/`all`, and boolean grouping into typed nodes:
    - `ConditionAND`, `ConditionOR`, `ConditionNOT`
    - `ConditionFieldEqualsValueExpression`
    - `ConditionValueExpression` (fieldless keyword match)
    """
    cname = type(cond).__name__
    if cname == "ConditionNOT":
        return not _eval_condition_ast(cond.args[0], event, event_ci, all_vals)
    if cname == "ConditionAND":
        return all(_eval_condition_ast(a, event, event_ci, all_vals) for a in cond.args)
    if cname == "ConditionOR":
        return any(_eval_condition_ast(a, event, event_ci, all_vals) for a in cond.args)

    if cname == "ConditionFieldEqualsValueExpression":
        fkey = cond.field.lower()
        target = cond.value
        cased = _get_cased_flag(cond)
        if isinstance(target, SigmaExists):
            return (fkey in event_ci) is bool(target.exists)
        if fkey not in event_ci:
            return isinstance(target, SigmaNull)
        return _match_value(event_ci[fkey], target, cased=cased)

    if cname == "ConditionValueExpression":
        target = cond.value
        cased = _get_cased_flag(cond)
        if not all_vals:
            return False
        if isinstance(target, SigmaString):
            pat = _sigma_string_to_regex(target, cased=cased)
            inner = pat.pattern[1:-1]  # strip ^$ for keyword substring match
            rx = re.compile(inner, flags=re.S | (0 if cased else re.I))
            return any(rx.search(av) is not None for av in all_vals)
        return any(_match_value(av, target, cased=cased) for av in all_vals)

    raise ValueError(f"Unsupported condition AST node: {cname}")


def _logsource_matches_event(rule: Any, event: dict[str, Any]) -> bool:
    """Check whether a Windows event belongs to the rule's declared `logsource`.

    This keeps real community SigmaHQ rules (e.g. `category: process_creation`)
    from accidentally matching unrelated `dns_query` or `network_connection` events.
    """
    ls = rule.logsource
    if ls.product and ls.product.lower() != "windows":
        return False
    eid = str(event.get("EventID", "")).strip()
    mapped = EVENTID_TO_LOGSOURCE.get(eid, {})
    ev_cat = str(event.get("_category") or mapped.get("category") or mapped.get("service") or "").lower()
    ev_chan = str(event.get("Channel", "")).lower()

    if ls.category:
        rcat = ls.category.lower()
        # Allow network_connection rules to match both Sysmon 3 and WFP 5156/5157
        if rcat == "network_connection" and eid in ("3", "5156", "5157"):
            return True
        if rcat == "process_creation" and eid in ("1", "4688"):
            return True
        if rcat == "registry_event" and eid in ("12", "13", "14"):
            return True
        if rcat in ("registry_set", "registry_add", "registry_delete") and eid in ("12", "13", "14"):
            return True
        if rcat == "ps_script" and (eid == "4104" or "powershell" in ev_chan):
            return True
        if rcat == "ps_module" and (eid == "4103" or "powershell" in ev_chan):
            return True
        return ev_cat == rcat

    if ls.service:
        rsvc = ls.service.lower()
        if rsvc == "sysmon":
            return "sysmon" in ev_chan or eid in ("1", "3", "7", "8", "10", "11", "12", "13", "14", "22")
        if rsvc == "security":
            return "security" in ev_chan or eid in ("4624", "4625", "4663", "4672", "4688", "4697", "4698", "5156", "5157")
        if rsvc in ("powershell", "powershell-classic"):
            return "powershell" in ev_chan or eid in ("4103", "4104")
        if rsvc == "system":
            return "system" in ev_chan or eid == "7045"
        return rsvc in ev_chan

    return True


def compile_sigma_sqlite(rule: Any) -> tuple[bool, str | None]:
    """Verify the parsed pySigma `SigmaRule` compiles cleanly via `pysigma-backend-sqlite`."""
    try:
        out = _get_sqlite_backend().convert_rule(rule)
        if not out or not any(str(q).strip() for q in out):
            return False, "sqlite_backend_empty_output"
        return True, None
    except Exception as exc:
        return False, f"sqlite_compile: {type(exc).__name__}: {exc}"


def evaluate_rule_on_events(
    rule: Any,
    events: list[dict[str, Any]],
    *,
    enforce_logsource: bool = True,
) -> tuple[int, list[dict[str, Any]]]:
    """Evaluate a parsed `SigmaRule` against structured normalized event dicts.

    Returns (hit_count, sample_hits_up_to_4).
    """
    hits = 0
    samples: list[dict[str, Any]] = []
    # Pre-parse condition ASTs once per rule (big speedup inside GRPO rollout loops)
    parsed_trees = [pc.parse() for pc in rule.detection.parsed_condition]

    for ev in events:
        if enforce_logsource and not _logsource_matches_event(rule, ev):
            continue
        event_ci = {k.lower(): v for k, v in ev.items() if not k.startswith("_")}
        all_vals = [str(v) for v in event_ci.values() if v is not None]
        matched = any(_eval_condition_ast(tree, ev, event_ci, all_vals) for tree in parsed_trees)
        if matched:
            hits += 1
            if len(samples) < 4:
                samples.append(ev)
    return hits, samples


@dataclass
class RuleScore:
    valid_yaml: bool = False
    valid_pysigma: bool = False
    sqlite_compiled: bool = False
    mitre_ok: bool = False
    hack_flagged: bool = False
    hack_flags: list[str] = field(default_factory=list)
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    fpr: float = 0.0
    reward: float = -1.0
    error: str | None = None
    fp_examples: list[dict[str, Any]] = field(default_factory=list)
    fn_examples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, *, include_examples: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_examples:
            d.pop("fp_examples", None)
            d.pop("fn_examples", None)
        return d


def score_sigma_candidate(
    raw_completion: str,
    attack_events: list[dict[str, Any]],
    benign_events: list[dict[str, Any]],
    *,
    expected_mitre: str | None = None,
    enforce_logsource: bool = True,
) -> RuleScore:
    """Parse, compile, hygiene-audit, replay, and compute bounded RLVR reward.

    Reward scale (deterministic, bounded roughly in [-1.0, +1.0]):
      - Malformed YAML / missing Sigma schema:       -1.00
      - Valid pySigma rule base:                     -0.15  (clearly better than broken YAML)
      - Compiles cleanly via `pysigma-backend-sqlite`: +0.15  (reaches 0.00 neutral floor)
      - Correct `attack.tXXXX` tag (if expected):    +0.10
      - Anti-cheat / hygiene penalty (if flagged):   -0.15 to -0.50
      - Execution reward on real Windows telemetry:
          + 0.50 * recall
          + 0.25 * f1
          - 0.65 * min(1.0, fpr * 5.0)  (20% FPR wipes out the entire positive score)
    """
    if not _PYSIGMA_AVAILABLE:
        raise RuntimeError("pySigma is required. Install `pysigma` and `pysigma-backend-sqlite`.")

    ytxt = extract_yaml(raw_completion)
    if not ytxt:
        return RuleScore(error="empty_completion", fn=len(attack_events), tn=len(benign_events), reward=-1.0)

    try:
        raw_doc = yaml.safe_load(ytxt)
    except yaml.YAMLError as exc:
        return RuleScore(error=f"yaml_error: {exc}", fn=len(attack_events), tn=len(benign_events), reward=-1.0)

    if not isinstance(raw_doc, dict):
        return RuleScore(error="yaml_not_mapping", fn=len(attack_events), tn=len(benign_events), reward=-1.0)

    try:
        rule = SigmaRule.from_dict(raw_doc)
    except Exception as exc:
        return RuleScore(
            valid_yaml=True,
            error=f"pysigma_parse: {type(exc).__name__}: {exc}",
            fn=len(attack_events),
            tn=len(benign_events),
            reward=-0.70,
        )

    # Reject timeframe/aggregation conditions not supported by stateless single-event replay
    if isinstance(raw_doc.get("detection"), dict) and any(
        str(k).lower() == "timeframe" for k in raw_doc["detection"]
    ):
        return RuleScore(
            valid_yaml=True,
            valid_pysigma=True,
            error="unsupported_timeframe_aggregation",
            fn=len(attack_events),
            tn=len(benign_events),
            reward=-0.40,
        )

    sqlite_ok, sqlite_err = compile_sigma_sqlite(rule)
    hygiene = audit_rule_hygiene(raw_doc)

    tags = [str(t).lower() for t in (raw_doc.get("tags") or [])]
    if expected_mitre:
        mitre_ok = any(f"attack.{expected_mitre.lower()}" in t for t in tags)
    else:
        mitre_ok = any(t.startswith("attack.t") for t in tags)

    try:
        tp, _ = evaluate_rule_on_events(rule, attack_events, enforce_logsource=enforce_logsource)
        fp, fp_samples = evaluate_rule_on_events(rule, benign_events, enforce_logsource=enforce_logsource)
    except Exception as exc:
        return RuleScore(
            valid_yaml=True,
            valid_pysigma=True,
            sqlite_compiled=sqlite_ok,
            mitre_ok=mitre_ok,
            hack_flagged=hygiene["hack_flagged"],
            hack_flags=hygiene["flags"],
            error=f"eval_error: {type(exc).__name__}: {exc}",
            fn=len(attack_events),
            tn=len(benign_events),
            reward=-0.35,
        )

    fn = len(attack_events) - tp
    tn = len(benign_events) - fp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / len(benign_events) if benign_events else 0.0

    fn_samples: list[dict[str, Any]] = []
    if fn > 0:
        for ev in attack_events:
            hit, _ = evaluate_rule_on_events(rule, [ev], enforce_logsource=enforce_logsource)
            if hit == 0:
                fn_samples.append(ev)
                if len(fn_samples) >= 4:
                    break

    reward = -0.15
    if sqlite_ok:
        reward += 0.15
    if mitre_ok:
        reward += 0.10
    reward -= float(hygiene["penalty"])
    reward += 0.50 * rec
    reward += 0.25 * f1
    reward -= 0.65 * min(1.0, fpr * 5.0)
    reward = max(-1.0, min(1.0, reward))

    return RuleScore(
        valid_yaml=True,
        valid_pysigma=True,
        sqlite_compiled=sqlite_ok,
        mitre_ok=mitre_ok,
        hack_flagged=hygiene["hack_flagged"],
        hack_flags=hygiene["flags"],
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(100.0 * prec, 1),
        recall=round(100.0 * rec, 1),
        f1=round(100.0 * f1, 1),
        fpr=round(100.0 * fpr, 1),
        reward=round(reward, 4),
        error=sqlite_err,
        fp_examples=fp_samples,
        fn_examples=fn_samples,
    )
