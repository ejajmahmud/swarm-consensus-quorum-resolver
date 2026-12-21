import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from swarm_consensus_quorum_resolver import (
    AgentProposal,
    ConsensusError,
    QuorumPolicy,
    canonicalize_claim,
    resolve_consensus,
)
from swarm_consensus_quorum_resolver.cli import main as cli_main


class TestSwarmConsensusQuorumResolver(unittest.TestCase):
    def test_canonicalizes_equivalent_claims_and_reaches_quorum(self):
        proposals = [
            AgentProposal("a1", "42.00", confidence=0.88, trust_score=0.95, rationale="Ledger check"),
            AgentProposal("a2", "42", confidence=0.84, trust_score=0.90, rationale="Formula check"),
            AgentProposal("a3", "43", confidence=0.70, trust_score=0.50, rationale="Rough estimate", evidence_tags=("approx",)),
        ]
        report = resolve_consensus(proposals, QuorumPolicy(quorum_threshold=0.66))
        self.assertEqual(report.status, "quorum_reached")
        self.assertEqual(report.winning_claim, "42")
        self.assertEqual(len(report.clusters), 2)
        self.assertEqual(len(report.dissents), 1)
        self.assertEqual(report.dissents[0].evidence_tags, ("approx",))

    def test_canonicalize_json_key_order_invariant(self):
        c1, h1 = canonicalize_claim({"b": 2, "a": 1})
        c2, h2 = canonicalize_claim({"a": 1, "b": 2})
        self.assertEqual(c1, c2)
        self.assertEqual(h1, h2)

    def test_low_trust_overconfident_outlier_cannot_steal_quorum(self):
        proposals = [
            AgentProposal("trusted-1", "allow", confidence=0.80, trust_score=0.95),
            AgentProposal("trusted-2", "allow", confidence=0.80, trust_score=0.95),
            AgentProposal("rogue-1", "deny", confidence=0.999, trust_score=0.20, rationale="Aggressive block"),
        ]
        report = resolve_consensus(proposals, QuorumPolicy(quorum_threshold=0.70))
        self.assertEqual(report.status, "quorum_reached")
        self.assertEqual(report.winning_claim, "allow")

    def test_tie_detection_and_no_quorum_reasons(self):
        tie_props = [
            AgentProposal("a1", "alpha", confidence=0.8, trust_score=1.0),
            AgentProposal("a2", "beta", confidence=0.8, trust_score=1.0),
        ]
        tie_report = resolve_consensus(tie_props, QuorumPolicy(quorum_threshold=0.6))
        self.assertEqual(tie_report.status, "tie")
        self.assertIsNone(tie_report.winning_claim)

        split_props = [
            AgentProposal("a1", "x", confidence=0.8, trust_score=1.0),
            AgentProposal("a2", "y", confidence=0.75, trust_score=1.0),
            AgentProposal("a3", "z", confidence=0.70, trust_score=1.0),
        ]
        no_q = resolve_consensus(split_props, QuorumPolicy(quorum_threshold=0.66))
        self.assertEqual(no_q.status, "no_quorum")
        self.assertTrue(any("quorum_threshold" in r for r in no_q.quorum_reasons))

    def test_duplicate_agent_raises_error(self):
        with self.assertRaises(ConsensusError):
            resolve_consensus([AgentProposal("dup", "yes"), AgentProposal("dup", "no")])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertEqual(demo_out["status"], "quorum_reached")

        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "props.json"
            inp.write_text(
                json.dumps(
                    {
                        "proposals": [
                            {"agent_id": "a1", "claim": "ok", "confidence": 0.9},
                            {"agent_id": "a2", "claim": "OK.", "confidence": 0.85},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc2 = cli_main(["--input", str(inp)])
            self.assertEqual(rc2, 0)
            parsed = json.loads(out_buf.getvalue())
            self.assertEqual(parsed["winning_claim"], "ok")


if __name__ == "__main__":
    unittest.main()
