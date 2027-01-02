from dataclasses import dataclass, field
from enum import Enum


def clamp(value, min_value=0.0, max_value=1.0):
    """The only utility function we need."""
    return max(min_value, min(value, max_value))


class ActionType(Enum):
    IDLE = "idle"
    VERIFY = "verify"
    COMMUNICATE = "communicate"
    BROADCAST = "broadcast"


class MemoryType(Enum):
    OBSERVE = "observed"
    VERIFY = "verified"
    HEAR = "heard"


@dataclass
class Action:
    type: ActionType
    claim_id: int | None = None
    target_agent_id: int | None = None

    def __post_init__(self):
        """Validate action parameters based on type."""
        if isinstance(self.type, str):
            self.type = ActionType(self.type)
        if self.type == ActionType.VERIFY and self.claim_id is None:
            raise ValueError("VERIFY action requires claim_id")
        if self.type == ActionType.COMMUNICATE:
            if self.claim_id is None or self.target_agent_id is None:
                raise ValueError(
                    "COMMUNICATE action requires claim_id and target_agent_id"
                )
        if self.type == ActionType.BROADCAST and (
            self.claim_id is None or self.target_agent_id is not None
        ):
            raise ValueError(
                "BROADCAST action requires claim_id and no target_agent_id"
            )


@dataclass
class Memory:
    id: int
    type: MemoryType
    timestamp: int
    source: int | None
    claim_id: int | None
    evidence: float | None
    # Transmission provenance of a HEAR memory, kept for telemetry only: agents
    # never act on it. sender_belief is the sender's belief before hearing noise.
    sender_belief: float | None = None
    action_type: ActionType | None = None


@dataclass(frozen=True, slots=True)
class HearRecord:
    """What processing one HEAR memory did to its recipient.

    Purely descriptive: produced while the memory is processed and never read
    back by the kernel.
    """

    tick: int  # Tick the memory was delivered and processed (always the same one)
    sender_id: int
    receiver_id: int
    claim_id: int
    action_type: ActionType | None  # COMMUNICATE or BROADCAST
    sender_belief: float | None  # At transmission, before hearing noise
    received_evidence: float  # After hearing noise and clipping
    belief_before: float
    belief_after: float
    accepted: bool  # Received evidence was within the confidence bound
    # Whether sender_belief itself was within the bound, i.e. the decision had
    # there been no hearing noise. None if sender_belief is unknown.
    accepted_without_noise: bool | None
    effective_learning_rate: float | None  # None if rejected
    trust_before: float
    trust_after: float

    @property
    def belief_delta(self) -> float:
        """Signed belief change caused by this message."""
        return self.belief_after - self.belief_before

    @property
    def trust_delta(self) -> float:
        """Signed change in the recipient's trust in the sender."""
        return self.trust_after - self.trust_before

    def truth_error_reduction(self, truth: bool) -> float:
        """
        How much closer to the truth this message moved the recipient.

        The truth is supplied by the evaluator rather than stored here, since
        records are built by agents, which have no access to it.

        :param truth: The ground truth of this record's claim
        :type truth: bool
        :return: Positive if accuracy improved, negative if it worsened
        :rtype: float
        """
        target = float(truth)
        return abs(self.belief_before - target) - abs(self.belief_after - target)


@dataclass(frozen=True, slots=True)
class ObservationEvent:
    """A world-generated observation opportunity.

    The world produces these; agents may notice and encode them into memories.
    An event carries a truth-grounded evidence signal and the agents who could
    potentially perceive it.
    """

    id: int
    tick: int
    claim_id: int
    evidence: float
    visible_agent_ids: tuple[int, ...]


@dataclass(slots=True)
class Snapshot:
    tick: int  # Current simulation tick
    observation_event_count: int  # Number of world observation events emitted this tick
    observed_ids: list[int]  # List of agent IDs that observed a claim this tick
    verified_ids: list[int]  # List of agent IDs that verified a claim this tick
    communicate_edges: list[
        tuple[int, int]
    ]  # List of (source, target) agent pairs that communicated this tick
    broadcast_edges: list[
        tuple[int, int]
    ]  # List of (source, target) agent pairs that broadcasted this tick
    num_memory_processing_agents: int  # Agents that processed >=1 new memory this tick
    num_belief_updating_agents: int  # Agents whose belief values changed this tick
    num_trust_updating_agents: int  # Agents whose trust values changed this tick
    agent_beliefs: dict[int, dict[int, float]]  # {agent_id: {claim_id: belief}}
    agent_memory_sizes: dict[int, int]  # {agent_id: memory_size}
    # One record per HEAR memory processed this tick, in processing order
    hear_records: list[HearRecord] = field(default_factory=list)


@dataclass(slots=True)
class ActionTrace:
    """Records what a single action execution caused, for accumulation in step()."""

    verified_ids: list[int] = field(default_factory=list)
    communicate_edges: list[tuple[int, int]] = field(default_factory=list)
    broadcast_edges: list[tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class MemoryProcessTrace:
    """Records the effect of processing a single memory, for accumulation in
    Agent.update_beliefs()."""

    belief_changed: bool = False
    trust_changed: bool = False
    hear_record: HearRecord | None = None


@dataclass(slots=True)
class AgentUpdateTrace:
    """Records what Agent.update_beliefs() did this tick, for accumulation in
    World.step()."""

    processed_memory: bool = False
    belief_changed: bool = False
    trust_changed: bool = False
    hear_records: list[HearRecord] = field(default_factory=list)
