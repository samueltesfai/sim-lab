from __future__ import annotations

from dataclasses import dataclass
import csv
import json
import math

from simlab.kernel_types import HearRecord, Snapshot
from simlab.world import World


@dataclass(frozen=True, slots=True)
class TelemetryRow:
    tick: int

    # ---------------------------------------------------------------------
    # Global belief distribution
    # Flattened across all agents and all claims.
    # Useful as a broad "what is the belief space doing?" signal.
    # ---------------------------------------------------------------------
    belief_mean: float
    belief_std: float
    belief_min: float
    belief_max: float

    # ---------------------------------------------------------------------
    # Belief movement / volatility
    # Compares current beliefs against the previous recorded snapshot.
    # ---------------------------------------------------------------------
    mean_abs_delta: float
    max_abs_delta: float

    # ---------------------------------------------------------------------
    # Truth alignment
    # Compares each belief to the actual world truth for that claim.
    # For True claims, target = 1.0.
    # For False claims, target = 0.0.
    # ---------------------------------------------------------------------
    mean_abs_error_to_truth: float
    max_abs_error_to_truth: float
    fraction_truth_aligned: float

    # ---------------------------------------------------------------------
    # Event / action counts
    #
    # num_observation_events: passive observation events emitted by the world
    # num_observations: observation memories actually formed by agents
    #   (events filtered through per-agent attention)
    # ---------------------------------------------------------------------
    num_observation_events: int
    num_observations: int
    num_verifications: int
    num_communicate_edges: int
    num_broadcast_edges: int

    # num_memory_processing_agents: agents that processed >=1 new memory this tick
    # num_belief_updating_agents: agents whose belief values changed this tick
    # num_trust_updating_agents: agents whose trust values changed this tick
    #   (may be nonzero even when no belief moved, since a rejected HEAR memory
    #   can still update trust in bounded-confidence social dynamics)
    num_memory_processing_agents: int
    num_belief_updating_agents: int
    num_trust_updating_agents: int

    # ---------------------------------------------------------------------
    # Social dynamics
    # ---------------------------------------------------------------------
    mean_claim_belief_variance: float  # mean per-claim variance of agent beliefs
    fraction_confident_wrong: (
        float  # fraction of (agent, claim) pairs: confident AND wrong
    )
    mean_trust: float  # mean of all realized trust entries
    trust_std: float  # std dev of realized trust entries

    # ---------------------------------------------------------------------
    # Runtime
    # ---------------------------------------------------------------------
    step_runtime_ms: float | None = None

    # The fields below come last, with defaults, so that existing exports keep
    # their column order and existing constructors keep working.

    # ---------------------------------------------------------------------
    # Social evidence
    # Each HEAR memory counts once. Every message is processed in the tick it
    # is delivered, so num_hear_processed is also the number delivered.
    # Truth counts and sums compare each message's recipient before and after.
    # ---------------------------------------------------------------------
    num_hear_processed: int = 0  # accepted + rejected
    num_hear_accepted: int = 0  # evidence within the confidence bound
    num_hear_rejected: int = 0
    num_hear_belief_changed: int = 0  # accepted does not imply changed
    hear_abs_delta_sum: float = 0.0  # summed |belief change|
    num_hear_truth_improving: int = 0
    num_hear_truth_worsening: int = 0
    hear_truth_error_reduction_sum: float = 0.0  # signed; > 0 means improved
    # Messages whose accept/reject outcome hearing noise flipped, holding the
    # recipient's belief fixed.
    num_hear_noise_enabled_acceptance: int = 0
    num_hear_noise_prevented_acceptance: int = 0

    # ---------------------------------------------------------------------
    # Trust updates
    # Each nonzero change counts, including repeats of one relationship.
    # ---------------------------------------------------------------------
    num_trust_updates: int = 0
    trust_abs_delta_sum: float = 0.0
    trust_delta_sum: float = 0.0
    max_abs_trust_delta: float = 0.0

    # trust_std ** 2 == trust_variance_within + trust_variance_between
    trust_variance_within: float = 0.0  # spread across one agent's own senders
    trust_variance_between: float = 0.0  # spread of agents' average trust

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "tick": self.tick,
            "belief_mean": self.belief_mean,
            "belief_std": self.belief_std,
            "belief_min": self.belief_min,
            "belief_max": self.belief_max,
            "mean_abs_delta": self.mean_abs_delta,
            "max_abs_delta": self.max_abs_delta,
            "mean_abs_error_to_truth": self.mean_abs_error_to_truth,
            "max_abs_error_to_truth": self.max_abs_error_to_truth,
            "fraction_truth_aligned": self.fraction_truth_aligned,
            "num_observation_events": self.num_observation_events,
            "num_observations": self.num_observations,
            "num_verifications": self.num_verifications,
            "num_communicate_edges": self.num_communicate_edges,
            "num_broadcast_edges": self.num_broadcast_edges,
            "num_memory_processing_agents": self.num_memory_processing_agents,
            "num_belief_updating_agents": self.num_belief_updating_agents,
            "num_trust_updating_agents": self.num_trust_updating_agents,
            "mean_claim_belief_variance": self.mean_claim_belief_variance,
            "fraction_confident_wrong": self.fraction_confident_wrong,
            "mean_trust": self.mean_trust,
            "trust_std": self.trust_std,
            "step_runtime_ms": self.step_runtime_ms,
            "num_hear_processed": self.num_hear_processed,
            "num_hear_accepted": self.num_hear_accepted,
            "num_hear_rejected": self.num_hear_rejected,
            "num_hear_belief_changed": self.num_hear_belief_changed,
            "hear_abs_delta_sum": self.hear_abs_delta_sum,
            "num_hear_truth_improving": self.num_hear_truth_improving,
            "num_hear_truth_worsening": self.num_hear_truth_worsening,
            "hear_truth_error_reduction_sum": self.hear_truth_error_reduction_sum,
            "num_hear_noise_enabled_acceptance": self.num_hear_noise_enabled_acceptance,
            "num_hear_noise_prevented_acceptance": self.num_hear_noise_prevented_acceptance,
            "num_trust_updates": self.num_trust_updates,
            "trust_abs_delta_sum": self.trust_abs_delta_sum,
            "trust_delta_sum": self.trust_delta_sum,
            "max_abs_trust_delta": self.max_abs_trust_delta,
            "trust_variance_within": self.trust_variance_within,
            "trust_variance_between": self.trust_variance_between,
        }

    def format_cli(self) -> str:
        runtime_str = (
            f" | runtime={self.step_runtime_ms:.3f}ms"
            if self.step_runtime_ms is not None
            else ""
        )

        tick_label = "Initial" if self.tick < 0 else f"Tick {self.tick:4d}"

        return (
            f"{tick_label} | "
            f"belief mean={self.belief_mean:.3f} std={self.belief_std:.3f} "
            f"min={self.belief_min:.3f} max={self.belief_max:.3f} | "
            f"Δabs_mean={self.mean_abs_delta:.4f} Δmax={self.max_abs_delta:.4f} | "
            f"truth_err_mean={self.mean_abs_error_to_truth:.4f} "
            f"truth_err_max={self.max_abs_error_to_truth:.4f} "
            f"aligned={self.fraction_truth_aligned:.2%} | "
            f"events: com={self.num_communicate_edges} | "
            f"bcast={self.num_broadcast_edges} | "
            f"obs_events={self.num_observation_events} | "
            f"obs={self.num_observations} | "
            f"ver={self.num_verifications} | "
            f"mem_proc={self.num_memory_processing_agents} "
            f"belief_upd={self.num_belief_updating_agents} "
            f"trust_upd={self.num_trust_updating_agents} | "
            f"bvar={self.mean_claim_belief_variance:.4f} "
            f"conf_wrong={self.fraction_confident_wrong:.2%} "
            f"trust_mean={self.mean_trust:.3f} trust_std={self.trust_std:.3f}"
            f"{runtime_str}"
        )


class Telemetry:
    def __init__(
        self,
        *,
        keep_history: bool = True,
        max_history: int | None = None,
        keep_hear_records: bool = False,
    ):
        """
        :param keep_history: Keep every recorded row in ``history``
        :type keep_history: bool
        :param max_history: Keep only this many of the most recent rows
        :type max_history: int | None
        :param keep_hear_records: Also keep every message's ``HearRecord`` in
            ``hear_records``. Off by default because it grows with the number
            of messages; ``max_history`` does not limit it.
        :type keep_hear_records: bool
        """
        if max_history is not None and max_history < 1:
            raise ValueError("max_history must be >= 1 or None")

        self.keep_history = keep_history
        self.max_history = max_history

        self.latest: TelemetryRow | None = None
        self.history: list[TelemetryRow] = []
        self.keep_hear_records = keep_hear_records
        self.hear_records: list[HearRecord] = []
        self._previous_beliefs: dict[int, dict[int, float]] | None = None

    @staticmethod
    def _truth_alignment_stats(
        beliefs: dict[int, dict[int, float]],
        truths: dict[int, bool],
        *,
        alignment_threshold: float = 0.2,
    ) -> tuple[float, float, float]:
        """
        Compute truth-alignment metrics across all agent/claim beliefs.

        For each belief:
        - if the claim is true, target belief is 1.0
        - if the claim is false, target belief is 0.0

        Metrics:
        - mean_abs_error_to_truth:
            Average absolute distance from the correct truth target.
        - max_abs_error_to_truth:
            Worst absolute distance from the correct truth target.
        - fraction_truth_aligned:
            Fraction of beliefs within `alignment_threshold` of the truth target.

        Claims not present in `truths` are skipped.
        """
        errors: list[float] = []

        for _agent_id, claim_beliefs in beliefs.items():
            for claim_id, belief_value in claim_beliefs.items():
                if claim_id not in truths:
                    continue

                target = 1.0 if truths[claim_id] else 0.0
                errors.append(abs(belief_value - target))

        if not errors:
            return 0.0, 0.0, 0.0

        n = len(errors)
        mean_abs_error = sum(errors) / n
        max_abs_error = max(errors)
        fraction_aligned = sum(err <= alignment_threshold for err in errors) / n

        return mean_abs_error, max_abs_error, fraction_aligned

    @staticmethod
    def _belief_stats(vals: list[float]) -> tuple[float, float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0, 0.0
        n = len(vals)
        mean = sum(vals) / n
        var = sum((x - mean) ** 2 for x in vals) / n  # population variance
        std = math.sqrt(var)
        return mean, std, min(vals), max(vals)

    @staticmethod
    def _claim_belief_variance(
        beliefs: dict[int, dict[int, float]],
        claim_ids: list[int],
    ) -> float:
        """
        Compute the mean per-claim variance of agent beliefs.

        For each claim, compute the population variance of all agents' beliefs
        for that claim, then average those variances across all claims.
        """
        if not claim_ids or not beliefs:
            return 0.0

        per_claim_variances: list[float] = []
        for claim_id in claim_ids:
            vals = [cb[claim_id] for cb in beliefs.values() if claim_id in cb]
            if len(vals) < 2:
                continue
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / len(vals)
            per_claim_variances.append(var)

        if not per_claim_variances:
            return 0.0
        return sum(per_claim_variances) / len(per_claim_variances)

    @staticmethod
    def _fraction_confident_wrong(
        beliefs: dict[int, dict[int, float]],
        truths: dict[int, bool],
        *,
        confidence_threshold: float = 0.5,
    ) -> float:
        """
        Fraction of (agent, claim) beliefs that are both confident and wrong.

        Confidence is ``abs(belief - 0.5) * 2``; a belief is "wrong" when it
        sits on the incorrect side of 0.5 relative to the ground truth.
        """
        total = 0
        confident_wrong = 0

        for _agent_id, claim_beliefs in beliefs.items():
            for claim_id, belief_value in claim_beliefs.items():
                if claim_id not in truths:
                    continue
                total += 1
                confidence = abs(belief_value - 0.5) * 2
                if confidence < confidence_threshold:
                    continue
                truth = truths[claim_id]
                if truth and belief_value < 0.5:
                    confident_wrong += 1
                elif not truth and belief_value > 0.5:
                    confident_wrong += 1

        if total == 0:
            return 0.0
        return confident_wrong / total

    @staticmethod
    def _trust_stats(agents: list) -> tuple[float, float]:
        """
        Compute mean and population std dev of all realized trust entries.

        Only trust entries that have been explicitly set (i.e., the underlying
        dict has been accessed at least once for that source) are included.
        Uninitialized default trust values are excluded.
        """
        vals: list[float] = []
        for agent in agents:
            vals.extend(agent.trust.values())

        if not vals:
            return 0.0, 0.0

        n = len(vals)
        mean = sum(vals) / n
        var = sum((x - mean) ** 2 for x in vals) / n
        return mean, math.sqrt(var)

    @staticmethod
    def _trust_variance_components(agents: list) -> tuple[float, float]:
        """
        Split the variance of realized trust entries into two parts.

        - within: how differently an agent trusts its own sources
        - between: how much agents differ in their average trust

        Both are population variances over the same entries as
        ``_trust_stats``, in squared trust units. Each agent is weighted by its
        number of realized entries, so the parts sum to ``trust_std ** 2``.
        Agents with no realized entries are excluded.

        :param agents: The agents whose trust is measured
        :type agents: list
        :return: (within-agent variance, between-agent variance)
        :rtype: tuple[float, float]
        """
        groups = [list(agent.trust.values()) for agent in agents if agent.trust]
        if not groups:
            return 0.0, 0.0

        total = sum(len(vals) for vals in groups)
        pooled_mean = sum(sum(vals) for vals in groups) / total
        within = 0.0
        between = 0.0
        for vals in groups:
            mean = sum(vals) / len(vals)
            within += sum((x - mean) ** 2 for x in vals)
            between += len(vals) * (mean - pooled_mean) ** 2
        return within / total, between / total

    @staticmethod
    def _hear_stats(
        records: list[HearRecord], truths: dict[int, bool]
    ) -> dict[str, int | float]:
        """
        Aggregate one tick's social messages into telemetry fields.

        Trust updates are included because processing a HEAR memory is the only
        thing that changes trust.

        :param records: The tick's records, one per processed message
        :type records: list[HearRecord]
        :param truths: Ground truth per claim
        :type truths: dict[int, bool]
        :return: ``TelemetryRow`` field name -> value
        :rtype: dict[str, int | float]
        """
        accepted = sum(r.accepted for r in records)
        belief_deltas = [r.belief_delta for r in records]
        reductions = [r.truth_error_reduction(truths[r.claim_id]) for r in records]
        trust_deltas = [r.trust_delta for r in records]

        return {
            "num_hear_processed": len(records),
            "num_hear_accepted": accepted,
            "num_hear_rejected": len(records) - accepted,
            "num_hear_belief_changed": sum(d != 0 for d in belief_deltas),
            "hear_abs_delta_sum": sum((abs(d) for d in belief_deltas), 0.0),
            "num_hear_truth_improving": sum(g > 0 for g in reductions),
            "num_hear_truth_worsening": sum(g < 0 for g in reductions),
            "hear_truth_error_reduction_sum": sum(reductions, 0.0),
            "num_hear_noise_enabled_acceptance": sum(
                r.accepted and r.accepted_without_noise is False for r in records
            ),
            "num_hear_noise_prevented_acceptance": sum(
                not r.accepted and r.accepted_without_noise is True for r in records
            ),
            "num_trust_updates": sum(d != 0 for d in trust_deltas),
            "trust_abs_delta_sum": sum((abs(d) for d in trust_deltas), 0.0),
            "trust_delta_sum": sum(trust_deltas, 0.0),
            "max_abs_trust_delta": max((abs(d) for d in trust_deltas), default=0.0),
        }

    @staticmethod
    def _delta_stats(
        before: dict[int, dict[int, float]] | None,
        after: dict[int, dict[int, float]],
    ) -> tuple[float, float]:
        """
        Compute delta statistics by comparing current beliefs against previous beliefs.
        Flattens all agent_id -> claim_id -> belief_value pairs into a single list.
        """
        if before is None:
            # First call - no previous state to compare against
            return 0.0, 0.0

        deltas = []
        for agent_id, claim_beliefs in after.items():
            if agent_id in before:
                prev_claims = before[agent_id]
                for claim_id, belief_value in claim_beliefs.items():
                    prev_value = prev_claims.get(claim_id, belief_value)
                    deltas.append(abs(belief_value - prev_value))
            else:
                # New agent - all beliefs are new
                for belief_value in claim_beliefs.values():
                    deltas.append(belief_value)

        if not deltas:
            return 0.0, 0.0
        n = len(deltas)
        return (sum(deltas) / n, max(deltas))

    def record_initial(self, world: World, *, tick: int = -1) -> TelemetryRow:
        """
        Record the initial world state before any simulation steps are processed.

        This creates a baseline telemetry row so plots and analysis can show
        where the simulation started before tick 0 was applied.

        Event/action counts are zero because no step has occurred yet.
        Delta metrics are zero because there is no prior recorded state.
        """
        # -----------------------------------------------------------------
        # 1. Capture current full belief state from the world
        # agent_id -> claim_id -> belief_value
        # -----------------------------------------------------------------
        agent_beliefs: dict[int, dict[int, float]] = world.get_agent_beliefs_snapshot()

        # -----------------------------------------------------------------
        # 2. Global belief distribution
        # -----------------------------------------------------------------
        vals: list[float] = []
        for claim_beliefs in agent_beliefs.values():
            vals.extend(claim_beliefs.values())

        belief_mean, belief_std, belief_min, belief_max = self._belief_stats(vals)

        # -----------------------------------------------------------------
        # 3. Initial movement / volatility
        # No prior state exists, so deltas are zero.
        # -----------------------------------------------------------------
        mean_abs_delta = 0.0
        max_abs_delta = 0.0

        # -----------------------------------------------------------------
        # 4. Truth alignment against static world truths
        # -----------------------------------------------------------------
        (
            mean_abs_error_to_truth,
            max_abs_error_to_truth,
            fraction_truth_aligned,
        ) = self._truth_alignment_stats(agent_beliefs, world.truths)

        # -----------------------------------------------------------------
        # 5. Social dynamics metrics
        # -----------------------------------------------------------------
        claim_ids = list(world.truths.keys())
        mean_claim_belief_variance = self._claim_belief_variance(
            agent_beliefs, claim_ids
        )
        fraction_confident_wrong = self._fraction_confident_wrong(
            agent_beliefs, world.truths
        )
        mean_trust, trust_std = self._trust_stats(world.agents)
        trust_variance_within, trust_variance_between = self._trust_variance_components(
            world.agents
        )

        # -----------------------------------------------------------------
        # 6. Initial baseline row
        # No events/actions have happened yet.
        # -----------------------------------------------------------------
        row = TelemetryRow(
            tick=tick,
            belief_mean=belief_mean,
            belief_std=belief_std,
            belief_min=belief_min,
            belief_max=belief_max,
            mean_abs_delta=mean_abs_delta,
            max_abs_delta=max_abs_delta,
            mean_abs_error_to_truth=mean_abs_error_to_truth,
            max_abs_error_to_truth=max_abs_error_to_truth,
            fraction_truth_aligned=fraction_truth_aligned,
            num_observation_events=0,
            num_observations=0,
            num_verifications=0,
            num_communicate_edges=0,
            num_broadcast_edges=0,
            num_memory_processing_agents=0,
            num_belief_updating_agents=0,
            num_trust_updating_agents=0,
            mean_claim_belief_variance=mean_claim_belief_variance,
            fraction_confident_wrong=fraction_confident_wrong,
            mean_trust=mean_trust,
            trust_std=trust_std,
            step_runtime_ms=None,
            trust_variance_within=trust_variance_within,
            trust_variance_between=trust_variance_between,
        )

        self.latest = row

        if self.keep_history:
            self.history.append(row)
            if self.max_history is not None and len(self.history) > self.max_history:
                extra = len(self.history) - self.max_history
                del self.history[0:extra]

        # Important: set previous beliefs so tick 0 deltas compare against
        # the actual initial world state.
        self._previous_beliefs = agent_beliefs

        return row

    def record(
        self,
        snapshot: Snapshot,
        world: World,
        *,
        step_runtime_ms: float | None = None,
    ) -> TelemetryRow:
        # -----------------------------------------------------------------
        # 1. Global belief distribution
        # Flatten all agent_id -> claim_id -> belief_value pairs into one
        # list. This is intentionally broad and claim-agnostic.
        # -----------------------------------------------------------------
        vals: list[float] = []
        for claim_beliefs in snapshot.agent_beliefs.values():
            vals.extend(claim_beliefs.values())

        belief_mean, belief_std, belief_min, belief_max = self._belief_stats(vals)

        # -----------------------------------------------------------------
        # 2. Belief movement / volatility
        # Compare current full belief state against the previous recorded
        # full belief state. The compact history does not store full beliefs.
        # -----------------------------------------------------------------
        mean_abs_delta, max_abs_delta = self._delta_stats(
            self._previous_beliefs,
            snapshot.agent_beliefs,
        )

        # -----------------------------------------------------------------
        # 3. Truth alignment
        # Compare beliefs against static world truths.
        # This is more semantically meaningful than raw belief mean.
        # -----------------------------------------------------------------
        (
            mean_abs_error_to_truth,
            max_abs_error_to_truth,
            fraction_truth_aligned,
        ) = self._truth_alignment_stats(
            snapshot.agent_beliefs,
            world.truths,
        )

        # -----------------------------------------------------------------
        # 4. Social dynamics metrics
        # -----------------------------------------------------------------
        claim_ids = list(world.truths.keys())
        mean_claim_belief_variance = self._claim_belief_variance(
            snapshot.agent_beliefs, claim_ids
        )
        fraction_confident_wrong = self._fraction_confident_wrong(
            snapshot.agent_beliefs, world.truths
        )
        mean_trust, trust_std = self._trust_stats(world.agents)
        trust_variance_within, trust_variance_between = self._trust_variance_components(
            world.agents
        )

        # -----------------------------------------------------------------
        # 5. Event/action counts + runtime
        # -----------------------------------------------------------------
        row = TelemetryRow(
            tick=snapshot.tick,
            belief_mean=belief_mean,
            belief_std=belief_std,
            belief_min=belief_min,
            belief_max=belief_max,
            mean_abs_delta=mean_abs_delta,
            max_abs_delta=max_abs_delta,
            mean_abs_error_to_truth=mean_abs_error_to_truth,
            max_abs_error_to_truth=max_abs_error_to_truth,
            fraction_truth_aligned=fraction_truth_aligned,
            num_observation_events=snapshot.observation_event_count,
            num_observations=len(snapshot.observed_ids),
            num_verifications=len(snapshot.verified_ids),
            num_communicate_edges=len(snapshot.communicate_edges),
            num_broadcast_edges=len(snapshot.broadcast_edges),
            num_memory_processing_agents=snapshot.num_memory_processing_agents,
            num_belief_updating_agents=snapshot.num_belief_updating_agents,
            num_trust_updating_agents=snapshot.num_trust_updating_agents,
            mean_claim_belief_variance=mean_claim_belief_variance,
            fraction_confident_wrong=fraction_confident_wrong,
            mean_trust=mean_trust,
            trust_std=trust_std,
            step_runtime_ms=step_runtime_ms,
            **self._hear_stats(snapshot.hear_records, world.truths),
            trust_variance_within=trust_variance_within,
            trust_variance_between=trust_variance_between,
        )

        self.latest = row

        if self.keep_hear_records:
            self.hear_records.extend(snapshot.hear_records)

        if self.keep_history:
            self.history.append(row)
            if self.max_history is not None and len(self.history) > self.max_history:
                extra = len(self.history) - self.max_history
                del self.history[0:extra]

        # Store full belief state privately for next-step delta computation.
        # Telemetry.history remains compact.
        self._previous_beliefs = snapshot.agent_beliefs

        return row

    def export_csv(self, path: str) -> None:
        rows = self.history
        fieldnames = list(TelemetryRow.__annotations__.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r.to_dict())

    def export_jsonl(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in self.history:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
