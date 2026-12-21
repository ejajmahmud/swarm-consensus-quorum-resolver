"""Swarm Consensus Quorum Resolver: calibrated weighted clustering and supermajority resolution."""
from .core import (
    AgentProposal,
    ClaimCluster,
    ConsensusError,
    ConsensusReport,
    DissentItem,
    QuorumPolicy,
    canonicalize_claim,
    proposals_from_dicts,
    resolve_consensus,
)

__version__ = "0.1.0"
__all__ = [
    "AgentProposal",
    "ClaimCluster",
    "ConsensusError",
    "ConsensusReport",
    "DissentItem",
    "QuorumPolicy",
    "canonicalize_claim",
    "proposals_from_dicts",
    "resolve_consensus",
]
