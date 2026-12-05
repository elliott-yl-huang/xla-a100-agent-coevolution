#!/usr/bin/env python3
"""Metadata review of an agent-proposed XLA IR or policy change (NOT a proof of correctness).

Only the Python standard library is used. Observed test gates must be independently
verified from raw logs; this program never executes XLA or verifies HLO semantics.

Two stages (references/IR_MODIFICATION_RUBRIC.md, "Weighted score"):
  design  S5, before implementation. The execution-time gates G2, G3, G5 and G6 may be PLANNED, with a
          specific, executable test plan in "plan". Decisions: REJECT_DESIGN, REVISE_DESIGN,
          READY_FOR_IMPLEMENTATION (S >= 3.0, every P4-P8 >= 3, no gate UNKNOWN, G1 PASS or N/A).
  final   S7, after the tests ran. PLANNED is not allowed. Decisions: REJECT_DESIGN, NEEDS_EVIDENCE (a
          gate still UNKNOWN), REVISE_DESIGN (S < 3.3), DESIGN_CONFIRMED.
"""
import argparse
import json
import pathlib
import sys

PRINCIPLES = [f"P{i}" for i in range(1, 9)]
WEIGHTS = {"P1": 1, "P2": 2, "P3": 2, "P4": 3, "P5": 3, "P6": 3, "P7": 3, "P8": 3}
GATES = [f"G{i}" for i in range(9)]
VALID_GATE = {"PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE", "PLANNED"}
EXECUTION_GATES = {"G2", "G3", "G5", "G6"}  # need tests that run; PLANNED at the design stage only
CRITICAL = {"P4", "P5", "P6", "P7", "P8"}
MIN_SCORE = {"design": 3.0, "final": 3.3}


def file_evidence_ok(root, ref):
    """Only evidence inside an explicit root is accepted; reject path traversal."""
    if not isinstance(ref, str) or not ref.strip() or ref.startswith(('http://', 'https://')):
        return False
    path = (root / ref).resolve()
    return path.is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size > 0


def evaluate(proposal, evidence_root=None, stage="design"):
    if stage not in MIN_SCORE:
        raise ValueError(f"stage must be one of {sorted(MIN_SCORE)}")
    errors = []
    principles = proposal.get("principles", {})
    gates = proposal.get("hard_gates", {})
    scores = {}
    for p in PRINCIPLES:
        obj = principles.get(p)
        if not isinstance(obj, dict):
            errors.append(f"{p}: missing principle object")
            continue
        score = obj.get("score")
        if type(score) is not int or not 0 <= score <= 4:
            errors.append(f"{p}: score must be an integer in [0,4]")
        else:
            scores[p] = score
        if not str(obj.get("rationale", "")).strip():
            errors.append(f"{p}: missing rationale")
        evid = obj.get("evidence")
        if not isinstance(evid, list) or not evid or not all(isinstance(x, str) and x.strip() for x in evid):
            errors.append(f"{p}: non-empty evidence references required")
        if evidence_root is not None and scores.get(p, 0) >= 3:
            for ref in evid if isinstance(evid, list) else []:
                if not file_evidence_ok(evidence_root, ref):
                    errors.append(f"{p}: missing/nonlocal evidence file: {ref}")
    for g in GATES:
        obj = gates.get(g)
        if not isinstance(obj, dict):
            errors.append(f"{g}: missing hard-gate object")
            continue
        status = obj.get("status")
        if status not in VALID_GATE:
            errors.append(f"{g}: status must be one of {sorted(VALID_GATE)}")
        if status == "PLANNED":
            if stage != "design":
                errors.append(f"{g}: PLANNED is allowed only at the design stage; the final stage needs PASS or FAIL")
            elif g not in EXECUTION_GATES:
                errors.append(f"{g}: only the execution-time gates {sorted(EXECUTION_GATES)} may be PLANNED")
            elif not str(obj.get("plan", "")).strip():
                errors.append(f"{g}: PLANNED requires a specific, executable test plan in 'plan'")
        if status in {"PASS", "NOT_APPLICABLE"} and not str(obj.get("evidence", "")).strip():
            errors.append(f"{g}: PASS or NOT_APPLICABLE requires evidence or justification")
        if evidence_root is not None and status == "PASS" and not file_evidence_ok(evidence_root, obj.get("evidence", "")):
            errors.append(f"{g}: PASS evidence must exist inside evidence root")
    for field in ("change_id", "change_type", "summary", "target_component", "workload_contract", "hardware_contract"):
        if not str(proposal.get(field, "")).strip():
            errors.append(f"missing required field: {field}")
    if proposal.get("change_type") in {"new_ir_op", "modify_ir_semantics", "new_dialect"}:
        alternatives = proposal.get("alternatives", {})
        if not isinstance(alternatives, dict) or not str(alternatives.get("existing_constructs", "")).strip() or not str(alternatives.get("why_insufficient", "")).strip():
            errors.append("IR change requires existing_constructs comparison and why_insufficient")
    if not isinstance(proposal.get("motivating_train_workloads"), list):
        errors.append("motivating_train_workloads must be a list")
    result = {"change_id": proposal.get("change_id"), "stage": stage, "valid_form": not errors, "errors": errors, "principle_scores": scores,
              "weighting": WEIGHTS, "hard_gate_status": {g: gates.get(g, {}).get("status", "UNKNOWN") for g in GATES}}
    if errors or len(scores) != 8:
        result.update(weighted_score=None, design_decision="REVISE_DESIGN")
        return result
    avg = sum(scores[p] * WEIGHTS[p] for p in PRINCIPLES) / sum(WEIGHTS.values())
    result["weighted_score"] = round(avg, 4)
    hard_failed = [g for g in GATES if gates[g]["status"] == "FAIL"]
    result["failed_hard_gates"] = hard_failed
    critical_failed = [p for p in CRITICAL if scores[p] < 3]
    result["low_critical_principles"] = sorted(critical_failed)
    # A not-applicable G2/G6/G7/G8 cannot waive correctness, corpus and leakage.
    if any(gates[g]["status"] == "NOT_APPLICABLE" for g in ("G0", "G2", "G5", "G7", "G8")):
        result["design_decision"] = "REJECT_DESIGN"
        result["errors"].append("G0/G2/G5/G7/G8 cannot be marked NOT_APPLICABLE")
    elif hard_failed or critical_failed or avg < 2.8:
        result["design_decision"] = "REJECT_DESIGN"
    else:
        unknown = [g for g in GATES if gates[g]["status"] == "UNKNOWN"]
        result["unknown_gates"] = unknown
        result["planned_gates"] = [g for g in GATES if gates[g]["status"] == "PLANNED"]
        g1_ok = gates["G1"]["status"] in {"PASS", "NOT_APPLICABLE"}
        if stage == "final" and unknown:
            result["design_decision"] = "NEEDS_EVIDENCE"
        elif avg < MIN_SCORE[stage] or not g1_ok or unknown:
            result["design_decision"] = "REVISE_DESIGN"
        else:
            result["design_decision"] = "READY_FOR_IMPLEMENTATION" if stage == "design" else "DESIGN_CONFIRMED"
    result["warning"] = ("Review of supplied metadata only: PASS claims are not verified; PLANNED tests must still run "
                         "and be re-scored at the final stage. Never auto-merge.")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("proposal", type=pathlib.Path)
    ap.add_argument("--stage", required=True, choices=sorted(MIN_SCORE),
                    help="design: S5, before implementation; final: S7, after the tests ran")
    ap.add_argument("--json", type=pathlib.Path, dest="output")
    ap.add_argument("--evidence-root", type=pathlib.Path, help="Require evidence files for positive scores and PASS gates")
    args = ap.parse_args()
    data = json.loads(args.proposal.read_text(encoding="utf-8"))
    res = evaluate(data, args.evidence_root, args.stage)
    payload = json.dumps(res, indent=2, sort_keys=True)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    return 0 if res["valid_form"] else 2


if __name__ == "__main__":
    sys.exit(main())
