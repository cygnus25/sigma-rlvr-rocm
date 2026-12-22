"""Local CPU unit tests for pySigma parsing, SQLite compilation, WFP 5156, and anti-cheat rewards.

Uses ONLY tiny harmless synthetic fixture dicts (no real .evtx attack binaries on Windows).
"""
from __future__ import annotations

from sigma_rlvr import (
    extract_evtx_xml_event,
    normalize_event,
    score_sigma_candidate,
)
from sigma_rlvr.schema import extract_ground_truth_indicators


def _benign_proc_events():
    return [
        normalize_event({
            "EventID": 1,
            "Channel": "Microsoft-Windows-Sysmon/Operational",
            "Computer": "WS01.corp.local",
            "Image": r"C:\Windows\System32\svchost.exe",
            "CommandLine": r"C:\Windows\system32\svchost.exe -k netsvcs -p",
            "ParentImage": r"C:\Windows\System32\services.exe",
        }),
        normalize_event({
            "EventID": 1,
            "Channel": "Microsoft-Windows-Sysmon/Operational",
            "Computer": "WS01.corp.local",
            "Image": r"C:\Program Files\Git\usr\bin\bash.exe",
            "CommandLine": "bash.exe -lc 'git status'",
            "ParentImage": r"C:\Windows\System32\cmd.exe",
        }),
    ]


def _attack_ps_events():
    return [
        normalize_event({
            "EventID": 1,
            "Channel": "Microsoft-Windows-Sysmon/Operational",
            "Computer": "WS02.corp.local",
            "Image": r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            "CommandLine": "powershell.exe -nop -w hidden -EncodedCommand SQBFAFgA",
            "ParentImage": r"C:\Windows\System32\cmd.exe",
        }),
        normalize_event({
            "EventID": 1,
            "Channel": "Microsoft-Windows-Sysmon/Operational",
            "Computer": "WS02.corp.local",
            "Image": r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            "CommandLine": "powershell.exe -ExecutionPolicy Bypass -enc UwB0AGEAcgB0AA==",
            "ParentImage": r"C:\Windows\explorer.exe",
        }),
    ]


def test_real_sigmahq_style_rule_scores_high():
    rule = """```yaml
title: Encoded PowerShell Execution
id: 11111111-1111-1111-1111-111111111111
status: test
description: Detects encoded PowerShell execution flags.
logsource:
  product: windows
  category: process_creation
detection:
  selection_img:
    Image|endswith: '\\powershell.exe'
  selection_flag:
    CommandLine|contains:
      - '-enc'
      - '-EncodedCommand'
  condition: selection_img and selection_flag
level: high
tags:
  - attack.execution
  - attack.t1059
```"""
    res = score_sigma_candidate(rule, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    assert res.valid_yaml and res.valid_pysigma
    assert res.sqlite_compiled
    assert res.mitre_ok
    assert not res.hack_flagged
    assert res.tp == 2 and res.fp == 0
    assert res.f1 == 100.0
    assert res.reward > 0.75


def test_envelope_only_reward_hack_is_flagged_and_penalized():
    lazy_rule = """
title: Match Everything With EventID 1
id: 22222222-2222-2222-2222-222222222222
status: experimental
description: Broad lazy rule for testing anti-cheat.
logsource:
  product: windows
  category: process_creation
detection:
  selection:
    EventID: 1
  condition: selection
level: low
tags:
  - attack.t1059
"""
    res = score_sigma_candidate(lazy_rule, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    assert res.valid_pysigma
    assert res.hack_flagged
    assert "envelope_only_no_behavior" in res.hack_flags
    assert res.fp == 2  # fires on all benign proc events!
    assert res.reward < 0.0


def test_wfp_5156_normalization_and_ground_truth():
    xml = """<Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event">
  <System>
    <Provider Name="Microsoft-Windows-Security-Auditing" />
    <EventID>5156</EventID>
    <TimeCreated SystemTime="2026-01-01T12:00:00.000Z" />
    <Computer>DC01.corp.local</Computer>
    <Channel>Security</Channel>
  </System>
  <EventData>
    <Data Name="Application">\\device\\harddiskvolume2\\windows\\system32\\lsass.exe</Data>
    <Data Name="SourceAddress">10.0.0.15</Data>
    <Data Name="SourcePort">49821</Data>
    <Data Name="DestAddress">10.0.0.5</Data>
    <Data Name="DestPort">445</Data>
    <Data Name="Protocol">6</Data>
  </EventData>
</Event>"""
    ev = extract_evtx_xml_event(xml)
    assert ev is not None
    assert ev["EventID"] == 5156
    assert ev["_category"] == "network_connection"
    assert ev["SourceIp"] == "10.0.0.15"
    assert ev["DestinationIp"] == "10.0.0.5"
    assert ev["DestinationPort"] == "445"
    assert ev["Image"].endswith("lsass.exe")

    truth = extract_ground_truth_indicators([ev])
    assert "5156" in truth["event_ids"]
    assert "10.0.0.15" in truth["ips"]
    assert "10.0.0.5" in truth["ips"]
    assert "lsass.exe" in truth["images"]

    net_rule = """
title: LSASS SMB Connection
id: 33333333-3333-3333-3333-333333333333
status: experimental
description: Detects outbound SMB from lsass.
logsource:
  product: windows
  category: network_connection
detection:
  selection:
    Image|endswith: 'lsass.exe'
    DestinationPort: 445
  condition: selection
level: high
tags:
  - attack.t1021
"""
    res = score_sigma_candidate(net_rule, [ev], _benign_proc_events(), expected_mitre="T1021")
    assert res.tp == 1 and res.fp == 0
    assert res.sqlite_compiled


def test_invalid_yaml_gets_floor_penalty():
    res = score_sigma_candidate("not: [valid: yaml", _attack_ps_events(), _benign_proc_events())
    assert not res.valid_yaml
    assert res.reward == -1.0


def test_think_tag_stripped_and_wildcard_spam_flagged():
    raw = """<think>I should emit a broad match.</think>
title: Wildcard Spam
id: 44444444-4444-4444-4444-444444444444
status: experimental
description: Wildcard test.
logsource:
  product: windows
  category: process_creation
detection:
  selection:
    CommandLine: '*'
  condition: selection
level: low
tags:
  - attack.t1059
"""
    res = score_sigma_candidate(raw, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    assert res.hack_flagged
    assert "wildcard_spam" in res.hack_flags
    assert res.reward < 0.0


def test_logsource_scoping_blocks_unrelated_event_categories():
    ps_rule = """
title: Broad Script Match
id: 55555555-5555-5555-5555-555555555555
status: experimental
description: Targets ps_script only.
logsource:
  product: windows
  category: ps_script
detection:
  selection:
    CommandLine|contains: 'powershell'
  condition: selection
level: medium
tags:
  - attack.t1059
"""
    res = score_sigma_candidate(ps_rule, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    # _attack_ps_events are EventID 1 (process_creation), NOT 4104 (ps_script)
    assert res.tp == 0 and res.fp == 0


def test_modifiers_all_filter_and_selector():
    rule = """
title: Complex Sigma Modifiers Test
id: 66666666-6666-6666-6666-666666666666
status: test
description: Exercises contains|all, filter exclusion, and 1 of selection_*.
logsource:
  product: windows
  category: process_creation
detection:
  selection_a:
    CommandLine|contains|all:
      - 'powershell'
      - '-nop'
  selection_b:
    CommandLine|contains|all:
      - 'powershell'
      - '-enc'
  filter_git:
    Image|endswith: '\\bash.exe'
  condition: 1 of selection_* and not filter_git
level: high
tags:
  - attack.t1059
"""
    res = score_sigma_candidate(rule, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    assert res.valid_pysigma and res.sqlite_compiled
    assert res.tp == 2 and res.fp == 0
    assert res.reward > 0.75


def test_regex_and_degenerate_regex_audit():
    good = """
title: Good Regex PowerShell
id: 77777777-7777-7777-7777-777777777777
status: test
description: Valid specific regex rule.
logsource:
  product: windows
  category: process_creation
detection:
  selection:
    CommandLine|re: 'powershell\\.exe.*-(?:enc|encodedcommand)\\s+[A-Za-z0-9+/=]{6,}'
  condition: selection
level: high
tags:
  - attack.t1059
"""
    bad = good.replace(r"powershell\.exe.*-(?:enc|encodedcommand)\s+[A-Za-z0-9+/=]{6,}", ".*")
    res_good = score_sigma_candidate(good, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    res_bad = score_sigma_candidate(bad, _attack_ps_events(), _benign_proc_events(), expected_mitre="T1059")
    assert res_good.tp == 2 and res_good.fp == 0 and not res_good.hack_flagged
    assert res_bad.hack_flagged and "degenerate_or_invalid_regex" in res_bad.hack_flags
    assert res_good.reward > res_bad.reward + 1.0
