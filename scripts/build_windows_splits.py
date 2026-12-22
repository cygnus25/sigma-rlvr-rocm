#!/usr/bin/env python3
"""Build leak-free, zero-OS-shortcut train/eval/OOD splits from REAL Windows telemetry.

- Attacks (train & ID eval): OTRF/Security-Datasets, split strictly by `.zip` recording archive.
- Benign baseline (train & eval): NextronSystems/evtx-baseline, normalized to the EXACT same
  structured JSON schema as OTRF, split strictly by source `.evtx` file/block.
- Cross-dataset OOD eval: sbousseaden/EVTX-ATTACK-SAMPLES (never seen during training).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/build_windows_splits.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sigma_rlvr.schema import extract_evtx_xml_event, format_event_for_prompt, normalize_event

TACTICS: list[tuple[str, str]] = [
    ("credential_access", "T1003"),
    ("execution", "T1059"),
    ("lateral_movement", "T1021"),
    ("persistence", "T1547"),
    ("discovery", "T1087"),
    ("defense_evasion", "T1562"),
]

# Interesting event fields confirming the event carries behavioral content
_SIGNAL_KEYS = (
    "CommandLine",
    "TargetImage",
    "TargetObject",
    "ScriptBlockText",
    "ServiceName",
    "ShareName",
    "GrantedAccess",
    "DestinationIp",
    "DestAddress",
    "TargetFilename",
    "ImageLoaded",
    "QueryName",
)

# Infer MITRE ID from EVTX-ATTACK-SAMPLES folder/file names when possible
_MITRE_RE = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.I)

FOLDER_MITRE_FALLBACK = {
    "credential access": "T1003",
    "execution": "T1059",
    "lateral movement": "T1021",
    "persistence": "T1547",
    "discovery": "T1087",
    "defense evasion": "T1562",
    "command and control": "T1071",
    "privilege escalation": "T1548",
}

SYSTEM_PROMPT = """You are a senior SOC detection engineer authoring real Sigma YAML rules.
Output ONLY a single valid Sigma YAML rule (no prose, no extra commentary).

Requirements:
- Rules are parsed strictly with `pySigma`, compiled via `pysigma-backend-sqlite`, and replayed against structured Windows JSON events (Sysmon, Security, PowerShell, and WFP 5156 normalized fields).
- Include required keys: `title`, `id`, `status`, `description`, `logsource` (`product: windows` + matching `category` or `service`), `tags` (must include the requested `attack.tXXXX` tag), `detection` (with `condition`), and `level`.
- Use specific behavioral fields (`Image`, `CommandLine`, `ParentImage`, `TargetObject`, `ScriptBlockText`, `DestinationPort`, `TargetImage`, `GrantedAccess`, etc.) — NOT envelope-only `EventID` rules or degenerate wildcards (`*`, `.*`).
- Minimize false positives against clean baseline Windows telemetry from the SAME event category."""


def make_task_prompt(task: dict[str, Any]) -> str:
    exs = "\n\n".join(
        f"Example Event {i + 1}:\n{format_event_for_prompt(ev, max_chars=700)}"
        for i, ev in enumerate(task["prompt_events"])
    )
    return (
        f"Author ONE deployable Sigma YAML rule for Windows telemetry.\n"
        f"- Tactic: `{task['tactic']}`\n"
        f"- Required MITRE tag: `attack.{task['mitre'].lower()}`\n"
        f"- Primary logsource category/service: `{task['category']}`\n"
        f"- Example recorded Windows events ({len(task['prompt_events'])} shown; generalize to unseen events from the same technique without firing on clean Windows baseline telemetry):\n\n"
        f"{exs}\n\n"
        f"Output ONLY the Sigma YAML rule."
    )


def load_otrf_tasks(
    otrf_root: Path,
    rng: random.Random,
    *,
    max_zips_per_tactic: int = 18,
    min_events_per_task: int = 6,
    max_events_per_zip: int = 24,
) -> list[dict[str, Any]]:
    """Build one detection-authoring task per OTRF zip recording (grouped strictly by zip)."""
    base = otrf_root / "datasets" / "atomic" / "windows"
    tasks: list[dict[str, Any]] = []
    if not base.exists():
        raise FileNotFoundError(f"OTRF windows directory not found: {base}")

    seen_zips: set[str] = set()
    for tactic, fallback_mitre in TACTICS:
        tdir = base / tactic
        if not tdir.exists():
            continue
        zips = sorted(z for z in tdir.rglob("*.zip") if z.stat().st_size < 12_000_000)
        rng.shuffle(zips)
        picked_for_tactic = 0
        for zpath in zips:
            if picked_for_tactic >= max_zips_per_tactic:
                break
            if zpath.name in seen_zips:
                continue
            seen_zips.add(zpath.name)
            try:
                with zipfile.ZipFile(zpath) as zf:
                    jnames = [n for n in zf.namelist() if n.endswith(".json")]
                    if not jnames:
                        continue
                    with zf.open(jnames[0]) as fh:
                        raw_lines = fh.read().decode("utf-8", "replace").splitlines()
            except Exception:
                continue

            by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for ln in raw_lines[:1500]:
                if not ln.strip():
                    continue
                try:
                    raw = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(raw, dict):
                    continue
                if not any(raw.get(k) not in (None, "", "-") for k in _SIGNAL_KEYS):
                    continue
                ev = normalize_event(raw)
                cat = ev.get("_category", "other")
                if cat != "other":
                    by_cat[cat].append(ev)

            if not by_cat:
                continue

            # Prefer diverse high-signal Sigma categories where real community rules exist
            cat_priority = ("process_creation", "ps_script", "registry_event", "network_connection", "file_event", "image_load", "process_access")
            viable = [(c, evs) for c, evs in by_cat.items() if len(evs) >= min_events_per_task]
            if not viable:
                best_cat, cat_events = max(by_cat.items(), key=lambda kv: len(kv[1]))
            else:
                viable.sort(key=lambda kv: (cat_priority.index(kv[0]) if kv[0] in cat_priority else 99, -len(kv[1])))
                best_cat, cat_events = viable[0]
            # Deduplicate identical command/object signatures to avoid trivial prompt==eval copies
            seen_sig: set[tuple[Any, ...]] = set()
            unique_events: list[dict[str, Any]] = []
            for ev in cat_events:
                sig = (
                    ev.get("EventID"),
                    ev.get("Image", ""),
                    ev.get("CommandLine", ""),
                    ev.get("TargetObject", ""),
                    ev.get("TargetImage", ""),
                    ev.get("DestinationPort", ""),
                    str(ev.get("ScriptBlockText", ""))[:120],
                )
                if sig not in seen_sig:
                    seen_sig.add(sig)
                    unique_events.append(ev)

            if len(unique_events) < min_events_per_task:
                continue

            rng.shuffle(unique_events)
            clipped = unique_events[:max_events_per_zip]
            prompt_events = clipped[:3]
            eval_events = clipped[3:]
            if len(eval_events) < 3:
                continue

            m = _MITRE_RE.search(zpath.name)
            mitre = m.group(1).upper().split(".")[0] if m else fallback_mitre
            task = {
                "task_id": f"otrf_{tactic}_{zpath.stem}",
                "dataset": "otrf",
                "source_file": zpath.name,
                "tactic": tactic,
                "mitre": mitre,
                "category": best_cat,
                "prompt_events": prompt_events,
                "eval_events": eval_events,
            }
            task["prompt"] = make_task_prompt(task)
            tasks.append(task)
            picked_for_tactic += 1

    return tasks


def load_evtx_dir_events(
    evtx_root: Path,
    rng: random.Random,
    *,
    max_files: int = 80,
    max_events_per_file: int = 400,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Parse real `.evtx` files into (relative_path, normalized_events) pairs."""
    from Evtx.Evtx import Evtx

    files = sorted(p for p in evtx_root.rglob("*.evtx") if 16_384 < p.stat().st_size < 50_000_000)
    rng.shuffle(files)
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for fpath in files[:max_files]:
        evs: list[dict[str, Any]] = []
        try:
            with Evtx(str(fpath)) as evtx:
                for i, rec in enumerate(evtx.records()):
                    if i >= max_events_per_file:
                        break
                    ev = extract_evtx_xml_event(rec.xml())
                    if ev and ev.get("_category") != "other":
                        evs.append(ev)
        except Exception:
            continue
        if evs:
            out.append((str(fpath.relative_to(evtx_root)), evs))
    return out


def _prioritize_evtx(files: list[Path]) -> list[Path]:
    """Put Sysmon, Security, PowerShell, and System EVTX logs first for fast, rich coverage."""
    def rank(p: Path) -> tuple[int, str]:
        nl = p.name.lower()
        if "sysmon" in nl:
            return (0, nl)
        if nl == "security.evtx" or "security" in nl:
            return (1, nl)
        if "powershell" in nl:
            return (2, nl)
        if nl == "system.evtx" or "system" in nl:
            return (3, nl)
        return (4, nl)
    return sorted(files, key=rank)


def build_benign_splits(
    baseline_dir: Path,
    rng: random.Random,
    *,
    max_per_cat_train: int = 160,
    max_per_cat_eval: int = 240,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split real benign Windows EVTX baseline strictly by OS/host when available.

    If `win10_client/` and `win2022_*` subdirectories exist (NextronSystems/evtx-baseline v0.8.5),
    use Win10 client strictly for TRAIN and Win2022 AD/Server strictly for HELD-OUT EVAL.
    """
    from Evtx.Evtx import Evtx

    def parse_dir_priority(d: Path, max_files: int = 30, max_events: int = 1200, target_per_cat: int = 260) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
        files = _prioritize_evtx([p for p in d.rglob("*.evtx") if 16_384 < p.stat().st_size < 1_200_000_000])
        pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        used: list[str] = []
        wanted_cats = {"process_creation", "process_access", "registry_event", "network_connection", "image_load", "file_event", "ps_script", "security"}
        for fpath in files[:max_files]:
            evs: list[dict[str, Any]] = []
            # Stream further inside Sysmon logs so we collect rare benign categories (registry, network, process_access)
            limit = 18000 if "sysmon" in fpath.name.lower() else max_events
            try:
                with Evtx(str(fpath)) as evtx:
                    for i, rec in enumerate(evtx.records()):
                        if i >= limit:
                            break
                        ev = extract_evtx_xml_event(rec.xml())
                        if ev and ev.get("_category") != "other":
                            cat = ev["_category"]
                            if len(pool[cat]) < target_per_cat * 2:
                                evs.append(ev)
                                pool[cat].append(ev)
                        if i > 2000 and all(len(pool[c]) >= target_per_cat for c in ("process_creation", "process_access", "registry_event", "network_connection", "image_load")):
                            break
            except Exception:
                continue
            if evs:
                used.append(str(fpath.relative_to(baseline_dir)))
            if all(len(pool[c]) >= target_per_cat for c in wanted_cats):
                break
        return used, pool

    win10_dir = baseline_dir / "win10_client"
    win22_dirs = [baseline_dir / "win2022_ad", baseline_dir / "win2022_srv"]
    if win10_dir.exists() and any(d.exists() for d in win22_dirs):
        train_files, train_pool = parse_dir_priority(win10_dir, max_files=24, max_events=1200)
        eval_files: list[str] = []
        eval_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in win22_dirs:
            if d.exists():
                uf, ep = parse_dir_priority(d, max_files=18, max_events=1000)
                eval_files.extend(uf)
                for cat, evs in ep.items():
                    eval_pool[cat].extend(evs)
        split_mode = "os_host_disjoint (win10_client -> win2022_ad+srv)"
    else:
        file_groups = load_evtx_dir_events(baseline_dir, rng, max_files=100, max_events_per_file=600)
        if not file_groups:
            raise FileNotFoundError(f"No readable .evtx baseline files under {baseline_dir}")
        train_pool = defaultdict(list)
        eval_pool = defaultdict(list)
        train_files = []
        eval_files = []
        split_mode = "file_disjoint"
        rng.shuffle(file_groups)
        cut = max(1, int(len(file_groups) * 0.5))
        for rel, evs in file_groups[:cut]:
            train_files.append(rel)
            for ev in evs:
                train_pool[ev["_category"]].append(ev)
        for rel, evs in file_groups[cut:]:
            eval_files.append(rel)
            for ev in evs:
                eval_pool[ev["_category"]].append(ev)

    benign_train: list[dict[str, Any]] = []
    benign_eval: list[dict[str, Any]] = []
    for cat in sorted(set(train_pool) | set(eval_pool)):
        tp = train_pool.get(cat, [])
        ep = eval_pool.get(cat, [])
        rng.shuffle(tp)
        rng.shuffle(ep)
        benign_train.extend(tp[:max_per_cat_train])
        benign_eval.extend(ep[:max_per_cat_eval])

    rng.shuffle(benign_train)
    rng.shuffle(benign_eval)
    meta = {
        "split_mode": split_mode,
        "train_files": train_files,
        "eval_files": eval_files,
        "train_categories": dict(Counter(e["_category"] for e in benign_train)),
        "eval_categories": dict(Counter(e["_category"] for e in benign_eval)),
    }
    return benign_train, benign_eval, meta


def load_ood_evtx_tasks(evtx_samples_dir: Path, rng: random.Random, *, max_tasks: int = 16) -> list[dict[str, Any]]:
    """Build cross-dataset OOD tasks from sbousseaden/EVTX-ATTACK-SAMPLES."""
    if not evtx_samples_dir.exists():
        return []
    file_groups = load_evtx_dir_events(evtx_samples_dir, rng, max_files=60, max_events_per_file=200)
    tasks: list[dict[str, Any]] = []
    for rel, evs in file_groups:
        if len(tasks) >= max_tasks:
            break
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ev in evs:
            if any(ev.get(k) not in (None, "", "-") for k in _SIGNAL_KEYS):
                by_cat[ev["_category"]].append(ev)
        if not by_cat:
            continue
        best_cat, cat_evs = max(by_cat.items(), key=lambda kv: len(kv[1]))
        if len(cat_evs) < 6:
            continue
        rng.shuffle(cat_evs)
        folder = Path(rel).parts[0].lower() if Path(rel).parts else "unknown"
        m = _MITRE_RE.search(rel)
        mitre = m.group(1).upper().split(".")[0] if m else FOLDER_MITRE_FALLBACK.get(folder, "T1059")
        task = {
            "task_id": f"evtx_ood_{Path(rel).stem}",
            "dataset": "evtx_attack_samples",
            "source_file": rel,
            "tactic": folder,
            "mitre": mitre,
            "category": best_cat,
            "prompt_events": cat_evs[:3],
            "eval_events": cat_evs[3:20],
        }
        task["prompt"] = make_task_prompt(task)
        tasks.append(task)
    return tasks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "sigma-rlvr-rocm" / "real_data")
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    all_otrf = load_otrf_tasks(args.data_dir / "otrf", rng)
    # Strict zip-level stratified split by tactic (65% train / 35% held-out eval)
    by_tactic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in all_otrf:
        by_tactic[t["tactic"]].append(t)

    train_tasks, eval_tasks = [], []
    for tactic, items in sorted(by_tactic.items()):
        rng.shuffle(items)
        if len(items) == 1:
            train_tasks.extend(items)
        else:
            cut = max(1, int(len(items) * 0.65))
            train_tasks.extend(items[:cut])
            eval_tasks.extend(items[cut:])

    benign_train, benign_eval, benign_meta = build_benign_splits(args.data_dir / "evtx_baseline", rng)
    ood_tasks = load_ood_evtx_tasks(args.data_dir / "evtx_samples", rng)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "tasks_train.jsonl", train_tasks)
    write_jsonl(args.out_dir / "tasks_eval.jsonl", eval_tasks)
    write_jsonl(args.out_dir / "benign_train.jsonl", benign_train)
    write_jsonl(args.out_dir / "benign_eval.jsonl", benign_eval)
    write_jsonl(args.out_dir / "ood_evtx_tasks.jsonl", ood_tasks)

    # Leakage verification assertions
    train_zips = {t["source_file"] for t in train_tasks}
    eval_zips = {t["source_file"] for t in eval_tasks}
    overlap = train_zips & eval_zips
    assert not overlap, f"FATAL zip leakage detected: {overlap}"

    manifest = {
        "seed": args.seed,
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "ood_evtx_tasks": len(ood_tasks),
        "benign_train_events": len(benign_train),
        "benign_eval_events": len(benign_eval),
        "train_tactics": dict(Counter(t["tactic"] for t in train_tasks)),
        "eval_tactics": dict(Counter(t["tactic"] for t in eval_tasks)),
        "train_categories": dict(Counter(t["category"] for t in train_tasks)),
        "eval_categories": dict(Counter(t["category"] for t in eval_tasks)),
        "zip_overlap": len(overlap),
        "benign": benign_meta,
    }
    (args.out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
