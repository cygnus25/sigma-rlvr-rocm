"""sigma_rlvr: real pySigma compilation, structured Windows event matching, and RLVR reward scoring."""

from .anti_cheat import audit_rule_hygiene
from .schema import (
    EVENTID_TO_LOGSOURCE,
    extract_evtx_xml_event,
    infer_category,
    normalize_event,
)
from .verifier import (
    RuleScore,
    compile_sigma_sqlite,
    evaluate_rule_on_events,
    extract_yaml,
    score_sigma_candidate,
)

__all__ = [
    "EVENTID_TO_LOGSOURCE",
    "RuleScore",
    "audit_rule_hygiene",
    "compile_sigma_sqlite",
    "evaluate_rule_on_events",
    "extract_evtx_xml_event",
    "extract_yaml",
    "infer_category",
    "normalize_event",
    "score_sigma_candidate",
]
