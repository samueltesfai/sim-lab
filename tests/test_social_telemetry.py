"""Social evidence and trust telemetry: per-message records and aggregates."""

import math
from collections import Counter

import pytest

from simlab.agent import Agent
from simlab.kernel_types import Action, ActionType, MemoryType
from simlab.telemetry import Telemetry
from simlab.world import World

SENDER, RECEIVER = 0, 1


def _agent(id: int, belief: float, **social) -> Agent:
    agent = Agent.from_dict(
        id, {"learning": {"rate": 0.5, "hear_weight": 1.0}, "social": social}
    )
    agent.beliefs[0] = belief
    return agent


def _world(agents, *, truth=True, hear_noise=0.0) -> World:
    """A world with no observations, where agents only do what `_send` scripts."""
    world = World.from_dict(
        agents,
        {
            "truths": {0: truth},
            "rng_seed": 0,
            "noise": {"HEAR": hear_noise},
            "observation": {"private_event_rate": 0.0, "global_event_rate": 0.0},
        },
    )
    for agent in agents:
        agent.choose_action = lambda _world: Action(ActionType.IDLE)
    return world


def _send(world, sender_id=SENDER, receiver_id=RECEIVER):
    action = Action(ActionType.COMMUNICATE, claim_id=0, target_agent_id=receiver_id)
    world.get_agent(sender_id).choose_action = lambda _world: action


def _step(world):
    telemetry = Telemetry()
    telemetry.record_initial(world)
    snapshot = world.step()
    return snapshot.hear_records, telemetry.record(snapshot, world)


def _exchange(sender_belief, receiver_belief, *, truth=True, noise=None, **social):
    """One message from SENDER to RECEIVER; `noise` is the exact noise added."""
    agents = [
        _agent(SENDER, sender_belief),
        _agent(RECEIVER, receiver_belief, **social),
    ]
    world = _world(agents, truth=truth)
    if noise is not None:
        world.rng.gauss = lambda _mu, _sigma: noise
    _send(world)
    records, row = _step(world)
    assert len(records) == 1
    return records[0], row


# --- Per-message records ---------------------------------------------------


def test_accepted_message_record_is_complete():
    record, row = _exchange(0.8, 0.6, noise=0.1, trust_update_rate=0.5)

    assert (record.tick, record.sender_id, record.receiver_id) == (0, SENDER, RECEIVER)
    assert record.claim_id == 0
    assert record.action_type is ActionType.COMMUNICATE
    assert record.sender_belief == 0.8
    assert record.received_evidence == pytest.approx(0.9)
    assert record.belief_before == 0.6
    assert record.accepted
    assert record.trust_before == 0.5
    assert record.effective_learning_rate == pytest.approx(0.25)  # 0.5 * 1.0 * 0.5
    assert record.belief_after == pytest.approx(0.6 + 0.25 * 0.3)
    assert record.trust_after == pytest.approx(0.5 + 0.5 * (0.7 - 0.5))

    assert row.num_hear_processed == row.num_hear_accepted == 1
    assert row.num_hear_rejected == 0
    assert row.num_hear_belief_changed == 1
    assert row.hear_abs_delta_sum == pytest.approx(0.075)


def test_accepted_message_without_movement_is_not_a_rejection():
    record, row = _exchange(0.6, 0.6)

    assert record.accepted
    assert record.belief_delta == 0
    assert record.effective_learning_rate > 0
    assert (row.num_hear_accepted, row.num_hear_belief_changed) == (1, 0)


def test_rejected_message():
    record, row = _exchange(0.9, 0.2, confidence_bound=0.1)

    assert not record.accepted
    assert record.effective_learning_rate is None
    assert record.belief_delta == 0
    assert (row.num_hear_processed, row.num_hear_rejected) == (1, 1)
    assert (row.num_hear_accepted, row.num_hear_belief_changed) == (0, 0)


def test_evidence_exactly_on_the_bound_is_accepted():
    record, _ = _exchange(0.75, 0.5, confidence_bound=0.25)
    assert record.accepted
    assert record.accepted_without_noise


def test_messages_in_one_tick_are_recorded_in_order_with_running_beliefs():
    agents = [_agent(0, 1.0), _agent(1, 0.5), _agent(2, 0.0)]
    world = _world(agents)
    _send(world, sender_id=0)
    _send(world, sender_id=2)
    records, row = _step(world)

    assert [r.sender_id for r in records] == [0, 2]
    assert records[0].belief_before == 0.5
    assert records[1].belief_before == records[0].belief_after
    assert records[1].belief_after == agents[1].beliefs[0]
    # Opposing moves must not cancel, as they would in a per-tick comparison.
    assert (row.num_hear_truth_improving, row.num_hear_truth_worsening) == (1, 1)
    assert row.hear_abs_delta_sum == pytest.approx(
        sum(abs(r.belief_delta) for r in records)
    )


def test_sender_belief_is_from_transmission_not_processing():
    # Agents 0 and 1 message each other. Agent 0 updates first, so by the time
    # agent 1 processes its message, agent 0's belief has already moved.
    agents = [_agent(0, 0.9), _agent(1, 0.1)]
    world = _world(agents)
    _send(world, sender_id=0, receiver_id=1)
    _send(world, sender_id=1, receiver_id=0)
    records, _ = _step(world)

    from_agent_0 = next(r for r in records if r.sender_id == 0)
    assert agents[0].beliefs[0] != 0.9
    assert from_agent_0.sender_belief == 0.9


def test_broadcast_records_one_message_per_recipient():
    agents = [_agent(i, 0.5 + i / 10) for i in range(4)]
    world = _world(agents)
    world.network[0] = [1, 2, 3]
    agents[0].choose_action = lambda _world: Action(ActionType.BROADCAST, claim_id=0)
    records, row = _step(world)

    assert [r.receiver_id for r in records] == [1, 2, 3]
    assert {r.action_type for r in records} == {ActionType.BROADCAST}
    assert row.num_hear_processed == row.num_broadcast_edges == 3


@pytest.mark.parametrize(
    ("truth", "sender_belief", "expected_sign"),
    [
        (True, 0.9, 1),
        (True, 0.1, -1),
        (False, 0.1, 1),
        (False, 0.9, -1),
        (True, 0.5, 0),
    ],
)
def test_truth_error_reduction(truth, sender_belief, expected_sign):
    record, row = _exchange(sender_belief, 0.5, truth=truth)

    assert record.truth_error_reduction(truth) == pytest.approx(expected_sign * 0.1)
    assert row.hear_truth_error_reduction_sum == pytest.approx(expected_sign * 0.1)
    assert row.num_hear_truth_improving == (expected_sign > 0)
    assert row.num_hear_truth_worsening == (expected_sign < 0)


def test_only_heard_memories_are_recorded(memory_seeder):
    agent = _agent(0, 0.5)
    memory_seeder(agent, memory_type=MemoryType.OBSERVE, evidence=1.0)
    memory_seeder(agent, memory_type=MemoryType.VERIFY, evidence=1.0)
    memory_seeder(agent, memory_type=MemoryType.HEAR, evidence=1.0, source=7)

    (record,) = agent.update_beliefs().hear_records
    assert record.sender_id == 7
    # Seeded directly, so there is no pre-noise belief to compare against.
    assert record.accepted_without_noise is None


# --- Hearing noise ---------------------------------------------------------


@pytest.mark.parametrize(
    ("sender_belief", "noise", "without_noise", "accepted"),
    [
        (0.62, 0.01, True, True),
        (0.62, 0.20, True, False),
        (0.90, -0.27, False, True),
        (0.90, 0.05, False, False),
        (0.62, 0.0, True, True),
        (0.90, 0.0, False, False),
    ],
)
def test_noise_effect_on_acceptance(sender_belief, noise, without_noise, accepted):
    record, row = _exchange(sender_belief, 0.6, noise=noise, confidence_bound=0.05)

    assert (record.accepted_without_noise, record.accepted) == (without_noise, accepted)
    assert row.num_hear_noise_enabled_acceptance == (accepted and not without_noise)
    assert row.num_hear_noise_prevented_acceptance == (without_noise and not accepted)


def test_clipped_evidence_is_judged_after_clipping():
    record, row = _exchange(0.9, 0.95, noise=5.0, confidence_bound=0.06)

    assert record.sender_belief == 0.9
    assert record.received_evidence == 1.0
    assert record.accepted
    assert row.num_hear_noise_prevented_acceptance == 0


# --- Trust updates ---------------------------------------------------------


@pytest.mark.parametrize(
    ("sender_belief", "receiver_belief", "expected"),
    [
        (0.5, 0.5, 0.25),  # agreement 1.0, above the default trust of 0.5
        (1.0, 0.5, 0.0),  # agreement 0.5, equal to it
        (0.0, 0.75, -0.125),  # agreement 0.25, below it
    ],
)
def test_trust_update_direction(sender_belief, receiver_belief, expected):
    record, row = _exchange(sender_belief, receiver_belief, trust_update_rate=0.5)

    assert record.trust_delta == pytest.approx(expected)
    assert row.num_trust_updates == (expected != 0)
    assert row.trust_delta_sum == pytest.approx(expected)
    assert row.trust_abs_delta_sum == pytest.approx(abs(expected))
    assert row.max_abs_trust_delta == pytest.approx(abs(expected))


def test_static_trust_realizes_an_entry_without_counting_an_update():
    agents = [_agent(SENDER, 0.9), _agent(RECEIVER, 0.5)]
    world = _world(agents)
    _send(world)
    (record,), row = _step(world)

    assert dict(agents[RECEIVER].trust) == {SENDER: 0.5}
    assert record.trust_before == record.trust_after == 0.5
    assert row.num_trust_updates == row.num_trust_updating_agents == 0


@pytest.mark.parametrize("update_on_rejection", [True, False])
def test_trust_after_rejection(update_on_rejection):
    agents = [
        _agent(SENDER, 1.0),
        _agent(
            RECEIVER,
            0.0,
            confidence_bound=0.1,
            trust_update_rate=0.5,
            update_trust_on_rejection=update_on_rejection,
        ),
    ]
    world = _world(agents)
    _send(world)
    (record,), row = _step(world)

    assert not record.accepted
    assert record.trust_delta == (-0.25 if update_on_rejection else 0.0)
    assert row.num_trust_updates == update_on_rejection
    # Recording must not create a trust entry the kernel wouldn't have.
    assert (SENDER in agents[RECEIVER].trust) == update_on_rejection


def test_repeated_updates_to_one_relationship_count_separately(memory_seeder):
    agent = _agent(RECEIVER, 0.5, trust_update_rate=0.5)
    world = _world([_agent(SENDER, 0.5), agent])
    # Agreement 1.0 raises trust to 0.75, then agreement 0.5 lowers it again.
    memory_seeder(agent, memory_type=MemoryType.HEAR, evidence=0.5, source=SENDER)
    memory_seeder(agent, memory_type=MemoryType.HEAR, evidence=1.0, source=SENDER)
    records, row = _step(world)

    assert [r.trust_delta for r in records] == pytest.approx([0.25, -0.125])
    assert records[1].trust_before == records[0].trust_after
    assert row.num_trust_updates == 2
    assert row.num_trust_updating_agents == 1
    assert row.trust_delta_sum == pytest.approx(0.125)
    assert row.trust_abs_delta_sum == pytest.approx(0.375)
    assert row.max_abs_trust_delta == pytest.approx(0.25)


# --- Trust variance --------------------------------------------------------


def _agents_with_trust(*trusts: dict[int, float]) -> list[Agent]:
    agents = [Agent(i) for i in range(len(trusts))]
    for agent, trust in zip(agents, trusts):
        agent.trust.update(trust)
    return agents


@pytest.mark.parametrize(
    ("trusts", "within", "between"),
    [
        ([{}, {}], 0.0, 0.0),
        ([{5: 0.9}], 0.0, 0.0),
        ([{5: 0.2}, {5: 0.8}, {}], 0.0, 0.09),  # single entries: all between
        ([{5: 0.2, 6: 0.8}, {5: 0.2, 6: 0.8}], 0.09, 0.0),  # equal means: all within
        # Unequal sizes: pooled mean 0.6, agent means 0.5 (n=3) and 0.9 (n=1).
        ([{5: 0.2, 6: 0.5, 7: 0.8}, {5: 0.9}], 0.045, 0.03),
    ],
)
def test_trust_variance_components(trusts, within, between):
    agents = _agents_with_trust(*trusts)

    assert Telemetry._trust_variance_components(agents) == pytest.approx(
        (within, between)
    )
    _, trust_std = Telemetry._trust_stats(agents)
    assert trust_std**2 == pytest.approx(within + between)


# --- Whole runs ------------------------------------------------------------


@pytest.mark.parametrize("bound", [0.05, 0.3, 1.0])
@pytest.mark.parametrize("action", ["COMMUNICATE", "BROADCAST"])
def test_invariants_hold_over_a_run(bound, action):
    settings = {
        "social": {
            "confidence_bound": bound,
            "trust_update_rate": 0.1,
            "update_trust_on_rejection": True,
        }
    }
    if action == "BROADCAST":
        settings["action_preference"] = {"BROADCAST": 1.0}
        settings["action_cost"] = {"COMMUNICATE": 1.0, "BROADCAST": 0.0}
    agents = [Agent.from_dict(i, settings, rng_seed=i) for i in range(12)]
    world = World.from_dict(agents, {"truths": {0: True, 1: False}, "rng_seed": 3})
    telemetry = Telemetry(keep_hear_records=True)
    telemetry.record_initial(world)

    for _ in range(40):
        snapshot = world.step()
        row = telemetry.record(snapshot, world)
        edges = snapshot.communicate_edges + snapshot.broadcast_edges

        # Every message is processed in the tick it was delivered.
        assert Counter((r.sender_id, r.receiver_id) for r in snapshot.hear_records) == (
            Counter(edges)
        )
        assert all(r.tick == snapshot.tick for r in snapshot.hear_records)
        assert row.num_hear_processed == len(edges)
        assert row.num_hear_processed == row.num_hear_accepted + row.num_hear_rejected
        assert row.num_hear_belief_changed <= row.num_hear_accepted
        assert row.num_trust_updates >= row.num_trust_updating_agents
        assert math.isclose(
            row.trust_std**2,
            row.trust_variance_within + row.trust_variance_between,
            abs_tol=1e-12,
        )

    assert telemetry.hear_records
    assert len(telemetry.hear_records) == sum(
        row.num_hear_processed for row in telemetry.history
    )


def test_hear_records_are_not_kept_by_default():
    world = _world([_agent(SENDER, 0.9), _agent(RECEIVER, 0.5)])
    _send(world)
    telemetry = Telemetry()
    row = telemetry.record(world.step(), world)

    assert row.num_hear_processed == 1
    assert telemetry.hear_records == []
