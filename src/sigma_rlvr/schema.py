"""Normalized Windows event schema (Sysmon + Security + WFP 5156 + PowerShell).

Fixes two gaps identified in `soc-realdata-rocm` and `log-triage-lora-rocm`:
1. Structured field preservation (no flat stringification) so real SigmaHQ rules
   evaluate natively via `pySigma` field semantics.
2. WFP Event ID 5156 (and Security 4688/4624) extraction (`SourceAddress`,
   `DestAddress`, `Application`, `DestPort`, `SourcePort`, `Protocol`).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Canonical mapping from Windows (Channel hint, EventID) -> Sigma logsource category
EVENTID_TO_LOGSOURCE: dict[str, dict[str, str]] = {
    "1": {"product": "windows", "category": "process_creation"},
    "4688": {"product": "windows", "category": "process_creation"},
    "3": {"product": "windows", "category": "network_connection"},
    "5156": {"product": "windows", "category": "network_connection"},
    "5157": {"product": "windows", "category": "network_connection"},
    "7": {"product": "windows", "category": "image_load"},
    "8": {"product": "windows", "category": "create_remote_thread"},
    "10": {"product": "windows", "category": "process_access"},
    "11": {"product": "windows", "category": "file_event"},
    "12": {"product": "windows", "category": "registry_event"},
    "13": {"product": "windows", "category": "registry_event"},
    "14": {"product": "windows", "category": "registry_event"},
    "22": {"product": "windows", "category": "dns_query"},
    "4104": {"product": "windows", "category": "ps_script"},
    "4103": {"product": "windows", "category": "ps_module"},
    "4624": {"product": "windows", "service": "security"},
    "4625": {"product": "windows", "service": "security"},
    "4663": {"product": "windows", "service": "security"},
    "4672": {"product": "windows", "service": "security"},
    "4697": {"product": "windows", "service": "security"},
    "4698": {"product": "windows", "service": "security"},
    "7045": {"product": "windows", "service": "system"},
}

# Field aliases that normalize Security/WFP/Sysmon events to SigmaHQ field conventions
_FIELD_ALIASES: dict[str, str] = {
    "NewProcessName": "Image",
    "ParentProcessName": "ParentImage",
    "ProcessName": "Image",
    "Application": "Image",
    "SourceAddress": "SourceIp",
    "DestAddress": "DestinationIp",
    "IpAddress": "SourceIp",
    "DestPort": "DestinationPort",
    "SubjectUserName": "User",
    "TargetUserName": "User",
}

KEEP_FIELDS: tuple[str, ...] = (
    "EventID",
    "Channel",
    "Provider_Name",
    "Computer",
    "Hostname",
    "Image",
    "OriginalFileName",
    "CommandLine",
    "ParentImage",
    "ParentCommandLine",
    "SourceImage",
    "TargetImage",
    "GrantedAccess",
    "CallTrace",
    "TargetObject",
    "Details",
    "EventType",
    "TargetFilename",
    "ImageLoaded",
    "Signed",
    "Signature",
    "SourceIp",
    "DestinationIp",
    "SourcePort",
    "DestinationPort",
    "DestinationHostname",
    "Protocol",
    "Direction",
    "SourceAddress",
    "DestAddress",
    "DestPort",
    "Application",
    "QueryName",
    "QueryResults",
    "ScriptBlockText",
    "ContextInfo",
    "Payload",
    "ServiceName",
    "ImagePath",
    "ServiceType",
    "ShareName",
    "RelativeTargetName",
    "LogonType",
    "AuthenticationPackageName",
    "User",
    "TargetUserName",
    "SubjectUserName",
    "IntegrityLevel",
    "Hashes",
    "Company",
    "Description",
    "Product",
)

_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_EVTX_NS = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}


def infer_category(event: dict[str, Any]) -> str:
    """Return canonical Sigma category/service label for an event dict."""
    eid = str(event.get("EventID", "")).strip()
    meta = EVENTID_TO_LOGSOURCE.get(eid)
    if meta:
        return meta.get("category") or meta.get("service") or "other"
    chan = str(event.get("Channel", "")).lower()
    if "powershell" in chan:
        return "ps_script"
    if "sysmon" in chan:
        return "sysmon_other"
    if "security" in chan:
        return "security"
    return "other"


def normalize_event(raw: dict[str, Any], *, max_value_len: int = 800) -> dict[str, Any]:
    """Normalize a raw Windows event (OTRF JSON or parsed EVTX) into a Sigma-friendly dict.

    Preserves original field names AND populates SigmaHQ canonical aliases (e.g.
    `SourceAddress` -> `SourceIp`, `DestAddress` -> `DestinationIp`, `Application` -> `Image`,
    `NewProcessName` -> `Image`) so both community rules and WFP 5156 rules match cleanly.
    """
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None or v == "" or v == "-":
            continue
        if isinstance(v, (dict, list)):
            continue
        sval = str(v).strip()
        if not sval or sval == "-":
            continue
        if len(sval) > max_value_len:
            sval = sval[:max_value_len]
        if k in KEEP_FIELDS or k in _FIELD_ALIASES:
            out[k] = sval
            alias = _FIELD_ALIASES.get(k)
            if alias and alias not in out:
                out[alias] = sval

    # Canonicalize EventID as integer when numeric (Sigma rules compare EventID as int or str)
    eid = raw.get("EventID")
    if eid is not None and str(eid).strip().isdigit():
        out["EventID"] = int(str(eid).strip())

    # Mirror Hostname <-> Computer for consistency across OTRF vs. EVTX
    if "Computer" in out and "Hostname" not in out:
        out["Hostname"] = out["Computer"]
    elif "Hostname" in out and "Computer" not in out:
        out["Computer"] = out["Hostname"]

    out["_category"] = infer_category(out)
    return out


def extract_evtx_xml_event(xml_str: str) -> dict[str, Any] | None:
    """Parse a single Windows EVTX XML record into the normalized dict schema."""
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return None

    def _text(xpath: str) -> str:
        el = root.find(xpath, _EVTX_NS)
        return (el.text or "").strip() if el is not None else ""

    raw: dict[str, Any] = {
        "EventID": _text(".//e:System/e:EventID"),
        "Channel": _text(".//e:System/e:Channel"),
        "Computer": _text(".//e:System/e:Computer"),
    }
    prov = root.find(".//e:System/e:Provider", _EVTX_NS)
    if prov is not None and prov.attrib.get("Name"):
        raw["Provider_Name"] = prov.attrib["Name"]
    tc = root.find(".//e:System/e:TimeCreated", _EVTX_NS)
    if tc is not None and tc.attrib.get("SystemTime"):
        raw["UtcTime"] = tc.attrib["SystemTime"][:19]

    for d in root.findall(".//e:EventData/e:Data", _EVTX_NS):
        name = d.attrib.get("Name", "").strip()
        val = (d.text or "").strip()
        if name and val and val != "-":
            raw[name] = val

    if not raw["EventID"]:
        return None
    return normalize_event(raw)


def extract_ground_truth_indicators(events: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Extract verified IOCs/fields from normalized events (including WFP 5156 fields)."""
    truth: dict[str, set[str]] = {"event_ids": set(), "images": set(), "ips": set(), "hosts": set()}
    image_keys = (
        "Image",
        "ParentImage",
        "SourceImage",
        "TargetImage",
        "NewProcessName",
        "ParentProcessName",
        "Application",
    )
    ip_keys = ("SourceIp", "DestinationIp", "IpAddress", "SourceAddress", "DestAddress")
    host_keys = ("Computer", "Hostname")

    for ev in events:
        if "EventID" in ev:
            truth["event_ids"].add(str(ev["EventID"]).strip())
        for hk in host_keys:
            if ev.get(hk):
                truth["hosts"].add(str(ev[hk]).strip().lower())
        for ik in image_keys:
            val = ev.get(ik)
            if val:
                sval = str(val).strip().lower()
                truth["images"].add(sval)
                truth["images"].add(Path(sval.replace("\\", "/")).name)
        for ipk in ip_keys:
            val = ev.get(ipk)
            if val:
                for ip in _IP_RE.findall(str(val)):
                    truth["ips"].add(ip)
    return truth


def format_event_for_prompt(ev: dict[str, Any], max_chars: int = 900) -> str:
    """Compact JSON string omitting internal underscore keys for LLM prompts."""
    clean = {k: v for k, v in ev.items() if not k.startswith("_")}
    parts = [f"  {k}: {v}" for k, v in clean.items()]
    return "\n".join(parts)[:max_chars]
