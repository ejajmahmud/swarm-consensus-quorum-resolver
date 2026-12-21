"""CLI entrypoint for Swarm Consensus Quorum Resolver."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import (
    AgentProposal,
    ConsensusError,
    QuorumPolicy,
    proposals_from_dicts,
    resolve_consensus,
)


def _demo_proposals() -> List[AgentProposal]:
    return [
        AgentProposal("verifier-1", "42.00", confidence=0.90, trust_score=0.95, rationale="Exact ledger sum", evidence_tags=("ledger",)),
        AgentProposal("verifier-2", "42", confidence=0.85, trust_score=0.90, rationale="Cross-checked SQL", evidence_tags=("sql",)),
        AgentProposal("verifier-3", "42.0", confidence=0.80, trust_score=0.85, rationale="Unit calculation", evidence_tags=("calc",)),
        AgentProposal("outlier-4", "43", confidence=0.99, trust_score=0.40, rationale="Rounded up", evidence_tags=("heuristic",)),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve multi-agent consensus with calibrated quorum thresholds")
    parser.add_argument("--demo", action="store_true", help="Run built-in consensus demo")
    parser.add_argument("--input", type=str, help="Path to JSON input containing proposals and optional policy")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide either --demo or --input <json>")

    try:
        if args.demo:
            proposals = _demo_proposals()
            policy = QuorumPolicy()
        else:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            proposals = proposals_from_dicts(raw.get("proposals", []))
            policy = QuorumPolicy(**raw.get("policy", {}))

        report = resolve_consensus(proposals, policy)
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ConsensusError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
