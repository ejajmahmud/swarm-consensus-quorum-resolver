"""Core consensus clustering, confidence calibration, and supermajority quorum engine."""
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ConsensusError(ValueError):
    """Raised when proposals or quorum policy configuration are invalid."""


@dataclass(frozen=True)
class QuorumPolicy:
    """Thresholds and calibration parameters for multi-agent consensus."""

    quorum_threshold: float = 0.66
    min_voters: int = 2
    min_margin: float = 0.10
    temperature: float = 1.25
    min_effective_weight: float = 0.01
    numeric_precision: int = 6

    def __post_init__(self) -> None:
        if not (0.5 <= self.quorum_threshold <= 1.0):
            raise ConsensusError("quorum_threshold must be in [0.5, 1.0]")
        if self.min_voters < 1:
            raise ConsensusError("min_voters must be >= 1")
        if not (0.0 <= self.min_margin < 1.0):
            raise ConsensusError("min_margin must be in [0.0, 1.0)")
        if self.temperature <= 0:
            raise ConsensusError("temperature must be > 0")


@dataclass(frozen=True)
class AgentProposal:
    """Single agent vote/claim submitted to consensus resolution."""

    agent_id: str
    claim: Any
    confidence: float = 0.8
    trust_score: float = 1.0
    expertise_multiplier: float = 1.0
    rationale: str = ""
    evidence_tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ConsensusError("agent_id must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ConsensusError(f"confidence must be in [0, 1] for {self.agent_id}")
        if not (0.0 <= self.trust_score <= 1.0):
            raise ConsensusError(f"trust_score must be in [0, 1] for {self.agent_id}")
        if self.expertise_multiplier <= 0:
            raise ConsensusError(f"expertise_multiplier must be > 0 for {self.agent_id}")


@dataclass(frozen=True)
class ClaimCluster:
    """Group of normalized equivalent claims and their aggregated weight."""

    claim_hash: str
    canonical_claim: str
    representative_claim: Any
    total_weight: float
    vote_share: float
    voter_ids: Tuple[str, ...]
    avg_confidence: float


@dataclass(frozen=True)
class DissentItem:
    """Structured summary of a minority cluster dissenting from the leading claim."""

    claim_hash: str
    canonical_claim: str
    vote_share: float
    voter_ids: Tuple[str, ...]
    rationales: Tuple[str, ...]
    evidence_tags: Tuple[str, ...]


@dataclass(frozen=True)
class ConsensusReport:
    """Final quorum resolution outcome with cluster breakdown and dissent summary."""

    status: str
    winning_claim_hash: Optional[str]
    winning_claim: Optional[str]
    winning_share: float
    runner_up_margin: float
    total_weight: float
    total_voters: int
    clusters: Tuple[ClaimCluster, ...]
    dissents: Tuple[DissentItem, ...]
    quorum_reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "winning_claim_hash": self.winning_claim_hash,
            "winning_claim": self.winning_claim,
            "winning_share": round(self.winning_share, 4),
            "runner_up_margin": round(self.runner_up_margin, 4),
            "total_weight": round(self.total_weight, 6),
            "total_voters": self.total_voters,
            "quorum_reasons": list(self.quorum_reasons),
            "clusters": [
                {
                    "claim_hash": c.claim_hash,
                    "canonical_claim": c.canonical_claim,
                    "total_weight": round(c.total_weight, 6),
                    "vote_share": round(c.vote_share, 4),
                    "voter_ids": list(c.voter_ids),
                    "avg_confidence": round(c.avg_confidence, 4),
                }
                for c in self.clusters
            ],
            "dissents": [
                {
                    "claim_hash": d.claim_hash,
                    "canonical_claim": d.canonical_claim,
                    "vote_share": round(d.vote_share, 4),
                    "voter_ids": list(d.voter_ids),
                    "rationales": list(d.rationales),
                    "evidence_tags": list(d.evidence_tags),
                }
                for d in self.dissents
            ],
        }


_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def canonicalize_claim(claim: Any, numeric_precision: int = 6) -> Tuple[str, str]:
    """Canonicalize text, numbers, or nested JSON structures and return (canonical_str, sha256_prefix)."""
    if isinstance(claim, bool):
        canon = "true" if claim else "false"
    elif isinstance(claim, (int, float)):
        if math.isnan(claim) or math.isinf(claim):
            raise ConsensusError("Claim number cannot be NaN or Inf")
        rounded = round(float(claim), numeric_precision)
        canon = f"{rounded:.{numeric_precision}f}".rstrip("0").rstrip(".") or "0"
        if canon == "-0":
            canon = "0"
    elif isinstance(claim, (dict, list, tuple)):
        canon = json.dumps(claim, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    elif claim is None:
        canon = "null"
    else:
        text = _WS_RE.sub(" ", str(claim).strip()).lower()
        if _NUM_RE.match(text):
            val = round(float(text), numeric_precision)
            canon = f"{val:.{numeric_precision}f}".rstrip("0").rstrip(".") or "0"
            if canon == "-0":
                canon = "0"
        else:
            canon = text.strip(" \t\r\n.,;:")

    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    return canon, digest


def _calibrate_confidence(raw_conf: float, temperature: float) -> float:
    """Apply temperature scaling in logit space to temper extreme 0.99/0.01 overconfidence."""
    eps = 1e-4
    p = min(1.0 - eps, max(eps, raw_conf))
    logit = math.log(p / (1.0 - p))
    scaled = logit / temperature
    return 1.0 / (1.0 + math.exp(-scaled))


def proposals_from_dicts(items: Sequence[Dict[str, Any]]) -> List[AgentProposal]:
    """Convert JSON-compatible dicts into AgentProposal instances."""
    out: List[AgentProposal] = []
    for item in items:
        out.append(
            AgentProposal(
                agent_id=str(item["agent_id"]),
                claim=item["claim"],
                confidence=float(item.get("confidence", 0.8)),
                trust_score=float(item.get("trust_score", 1.0)),
                expertise_multiplier=float(item.get("expertise_multiplier", 1.0)),
                rationale=str(item.get("rationale", "")),
                evidence_tags=tuple(str(t) for t in item.get("evidence_tags", [])),
            )
        )
    return out


def resolve_consensus(
    proposals: Sequence[AgentProposal],
    policy: Optional[QuorumPolicy] = None,
) -> ConsensusReport:
    """Cluster normalized agent claims and resolve weighted supermajority quorum."""
    cfg = policy or QuorumPolicy()
    if not proposals:
        raise ConsensusError("At least one AgentProposal is required")

    seen_agents = set()
    buckets: Dict[str, List[Tuple[AgentProposal, str, float]]] = {}

    for prop in proposals:
        if prop.agent_id in seen_agents:
            raise ConsensusError(f"Duplicate vote from agent_id '{prop.agent_id}'")
        seen_agents.add(prop.agent_id)

        canon, claim_hash = canonicalize_claim(prop.claim, cfg.numeric_precision)
        calib_conf = _calibrate_confidence(prop.confidence, cfg.temperature)
        weight = max(
            cfg.min_effective_weight,
            calib_conf * prop.trust_score * prop.expertise_multiplier,
        )
        buckets.setdefault(claim_hash, []).append((prop, canon, weight))

    total_weight = sum(w for entries in buckets.values() for _, _, w in entries)
    clusters: List[ClaimCluster] = []

    for claim_hash, entries in buckets.items():
        cluster_weight = sum(w for _, _, w in entries)
        share = (cluster_weight / total_weight) if total_weight > 0 else 0.0
        avg_conf = sum(p.confidence for p, _, _ in entries) / len(entries)
        clusters.append(
            ClaimCluster(
                claim_hash=claim_hash,
                canonical_claim=entries[0][1],
                representative_claim=entries[0][0].claim,
                total_weight=cluster_weight,
                vote_share=share,
                voter_ids=tuple(p.agent_id for p, _, _ in entries),
                avg_confidence=avg_conf,
            )
        )

    clusters.sort(key=lambda c: (-c.total_weight, -len(c.voter_ids), c.claim_hash))
    leader = clusters[0]
    runner_up_share = clusters[1].vote_share if len(clusters) > 1 else 0.0
    margin = leader.vote_share - runner_up_share

    is_tie = (
        len(clusters) > 1
        and abs(clusters[0].total_weight - clusters[1].total_weight) < 1e-9
    )

    reasons: List[str] = []
    if len(proposals) < cfg.min_voters:
        reasons.append(f"total_voters {len(proposals)} < min_voters {cfg.min_voters}")
    if leader.vote_share + 1e-9 < cfg.quorum_threshold:
        reasons.append(
            f"leader share {leader.vote_share:.3f} < quorum_threshold {cfg.quorum_threshold:.3f}"
        )
    if len(clusters) > 1 and margin + 1e-9 < cfg.min_margin:
        reasons.append(f"margin {margin:.3f} < min_margin {cfg.min_margin:.3f}")

    if is_tie:
        status = "tie"
        win_hash = None
        win_claim = None
    elif reasons:
        status = "no_quorum"
        win_hash = None
        win_claim = None
    else:
        status = "quorum_reached"
        win_hash = leader.claim_hash
        win_claim = leader.canonical_claim

    dissents: List[DissentItem] = []
    for cl in clusters[1:]:
        entries = buckets[cl.claim_hash]
        rationales = tuple(p.rationale.strip() for p, _, _ in entries if p.rationale.strip())
        tags: List[str] = []
        seen_tags = set()
        for p, _, _ in entries:
            for t in p.evidence_tags:
                if t not in seen_tags:
                    seen_tags.add(t)
                    tags.append(t)
        dissents.append(
            DissentItem(
                claim_hash=cl.claim_hash,
                canonical_claim=cl.canonical_claim,
                vote_share=cl.vote_share,
                voter_ids=cl.voter_ids,
                rationales=rationales,
                evidence_tags=tuple(tags),
            )
        )

    return ConsensusReport(
        status=status,
        winning_claim_hash=win_hash,
        winning_claim=win_claim,
        winning_share=leader.vote_share,
        runner_up_margin=margin,
        total_weight=total_weight,
        total_voters=len(proposals),
        clusters=tuple(clusters),
        dissents=tuple(dissents),
        quorum_reasons=tuple(reasons),
    )
