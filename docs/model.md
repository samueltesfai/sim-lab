# Simulation Model

This document describes the conceptual model implemented by the simulation
kernel: how the world, agents, events, memories, and beliefs fit
together, and what happens during a tick.

For how to *configure* a scenario (the YAML schema, defaults, validation rules,
and CLI), see [`docs/config.md`](config.md).

## Table of Contents

- [Overview](#overview)
- [Tick Lifecycle](#tick-lifecycle)
- [Core Abstractions](#core-abstractions)
  - [World](#world)
  - [Agents](#agents)
  - [Actions](#actions)
  - [World Events](#world-events)
  - [Memories](#memories)
  - [Beliefs](#beliefs)
  - [Trust](#trust)
  - [Network](#network)
- [Information Channels](#information-channels)
  - [Observation](#observation)
  - [Verification](#verification)
  - [Hearing](#hearing)
- [Agent Decision Model](#agent-decision-model)
  - [Candidate actions](#candidate-actions)
  - [Action scoring](#action-scoring)
  - [Preferences and costs](#preferences-and-costs)
- [Belief Update Model](#belief-update-model)
  - [Memory backlog](#memory-backlog)
  - [Update equation](#update-equation)
  - [Learning-rate calculation](#learning-rate-calculation)
- [Social Telemetry](#social-telemetry)
  - [Message records](#message-records)
  - [Per-tick fields](#per-tick-fields)
  - [Trust variance](#trust-variance)
- [Current Model Behavior](#current-model-behavior)
- [Current Limitations](#current-limitations)

## Overview

The model is a discrete-time, agent-based simulation of belief dynamics on a
directed social network. Agents hold beliefs about claims, accumulate epistemic
memories, choose actions based on simple heuristics, and update beliefs from new
memories over time.

At a high level, the model combines three information channels:

1. **Observation**: passive, world-driven exposure to truth-anchored evidence
2. **Verification**: active, agent-chosen truth-checking
3. **Hearing**: social transmission from other agents through communication or broadcast

The implementation provides a configurable core for exploring information
diffusion, belief updating, and action selection in networked populations.

---

## Tick Lifecycle

A single tick of `World.step()` proceeds as follows:

1. **Generate world events** — `generate_observation_events()` emits private
   per-agent events plus an optional global event.
2. **Deliver visible events** — `deliver_observation_events()` offers each event
   to its `visible_agent_ids`; agents that notice it (per `observation_attention`)
   encode it (per `observation_bias`) into an `OBSERVE` memory.
3. **Choose and execute actions** — each agent selects one action via
   `choose_action(world)` and executes it via `act(world, action)`. All new
   memories for the tick are accumulated before any belief updating occurs.
4. **Process memories** — each agent processes its pending memories and updates
   beliefs (see [Belief Update Model](#belief-update-model)).
5. **Snapshot** — the world produces a `Snapshot` and advances `tick`.

The `Snapshot` contains:

- the processed tick
- the number of observation events emitted this tick
- observed agent IDs
- verified agent IDs
- communication edges and broadcast edges
- full belief state for all agents and claims
- agent memory sizes
- three agent-update counts: how many agents processed a new memory, how many
  had a belief value change, and how many had a trust value change this tick.
  These can diverge — a HEAR memory rejected by bounded confidence can still
  update trust without moving belief (see [Trust](#trust)).
- one `HearRecord` per social message processed this tick (see
  [Social Telemetry](#social-telemetry))

The snapshot is consumed by visualization and other external tooling but does
not affect simulation behavior.

---

## Core Abstractions

### World

The `World` is the environment shared by all agents. It owns:

- the ground-truth value of each claim (`truths`)
- per-channel noise levels (`noise`)
- the directed social `network`
- the observation event rates (`private_event_rate`, `global_event_rate`)
- the collection of agents

The world also drives time: each call to `World.step()` advances the simulation
by one tick (see [Tick Lifecycle](#tick-lifecycle)). The world is the only thing
with access to objective truth; agents only ever see noisy, channel-mediated
signals derived from it.

### Agents

An `Agent` is a single mind in the population. Each agent carries its own:

- `beliefs` about claims and `trust` toward other agents
- a `memory` list of epistemic inputs
- cognition parameters governing perception and learning
- action parameters governing decision-making

Cognition and action parameters are **per agent**, so a single run can mix
several agent types (e.g. attentive, distracted, skeptical). These parameters are
construction-time inputs supplied by configuration; once built, each agent
carries its own copy. See [Agent Profiles](#preferences-and-costs) below and the
[config reference](config.md) for the YAML schema.

### Actions

Actions represent intentional decisions available to agents during a tick.

`ActionType` includes:

- `IDLE`
- `VERIFY`
- `COMMUNICATE`
- `BROADCAST`

These are **decision-level constructs**: they represent what an agent is trying
to do during a tick.

An `Action` contains:

- `type: ActionType`
- `claim_id: int | None` — the claim the action concerns; required for all
  non-idle actions
- `target_agent_id: int | None` — the recipient of a `COMMUNICATE` action;
  not applicable to the other action types

Every action that isn't `IDLE` is therefore always in reference to either a
world claim, a specific target agent, or both. The current set is intentionally
minimal — it covers the key epistemic behaviors (truth-checking, passive
exposure, direct and broadcast communication) well enough for initial
experimentation, and is expected to grow as the model matures.

### World Events

World events represent external conditions or signals generated by the
environment. They are **not** themselves memories and do **not** directly update
beliefs.

An `ObservationEvent` contains:

- `id`: monotonically increasing event id
- `tick`: world tick at which the event was emitted
- `claim_id`: claim the event concerns
- `evidence`: truth-grounded, noisy signal value in `[0, 1]`
- `visible_agent_ids`: the agents who could potentially perceive the event

Agents may notice world events depending on their attention parameters. Noticed
events are encoded into subjective memories, potentially with a systematic
perceptual bias. Belief updates operate over memories, not directly over world
events. This is the central separation in the model:

```text
World produces signals (events).
Agents attend to signals (attention).
Agents encode signals as memories (perception).
Agents update beliefs from memories (learning).
```

The kernel emits two visibility patterns today:

- **private events**, each visible to a single agent
- **global events**, visible to every agent

Other wider-reaching events (localized clusters, shocks, campaigns) are deferred
to future work.

The strict separation between world events and memories is also intentionally
inspired by how belief formation works in practice: people are not directly
shaped by objective external events. The same incident passes through each
observer's own attentional and perceptual filter before becoming an internal
representation they reason from. Two agents exposed to the same global event can
walk away with different encoded memories — and therefore different belief
updates — purely because of differences in bias. This is the mechanism the model
uses to represent the everyday reality that people can witness the same thing and
come to different conclusions.

### Memories

Memories represent epistemic inputs that may later affect beliefs.

`MemoryType` includes:

- `OBSERVE`
- `VERIFY`
- `HEAR`

These are **evidence-level constructs**: they represent the source/channel of
information that may later affect beliefs.

A `Memory` contains:

- `id`: index in the agent's memory list
- `type`: `MemoryType`
- `timestamp`: world tick at which the memory was created
- `source`: originating agent id, if applicable
- `claim_id`: claim the memory concerns
- `evidence`: scalar support value in `[0, 1]`
- `sender_belief`, `action_type`: for `HEAR` only, the sender's belief before
  hearing noise and the action that sent the message. Kept for telemetry;
  agents never act on them.

Memories store already-formed evidence. Evidence is produced by the world
(observation/verification) or by social interaction (hearing) and encoded by the
agent before being stored, so every memory carries an explicit `claim_id` and
`evidence`.

### Beliefs

Each agent stores a belief value for each claim:

- `belief = 0.0` means maximal confidence that the claim is false
- `belief = 0.5` means uncertainty / neutrality
- `belief = 1.0` means maximal confidence that the claim is true

Beliefs are stored as:

```python
self.beliefs: defaultdict[int, float]
```

Unseen claims default to a random value in `[0, 1]` using the agent's private
RNG. This produces heterogeneous initial beliefs without explicit initialization
logic.

### Trust

Each agent maintains a trust value for other agents:

```python
self.trust: defaultdict[int, float]
```

Trust defaults to the agent's `S` for any unseen other agent.

Trust currently affects only social hearing (`MemoryType.HEAR`) during belief
updates: it controls how much weight a socially received memory has in the
learning rule.

Trust is not necessarily static. Two additional per-agent parameters govern
its dynamics:

- `social_confidence_bound` caps how far heard evidence may sit from the
  agent's current belief and still be accepted; evidence outside the bound
  contributes an effective learning rate of `0.0` for that memory.
- `social_trust_update_rate` (default `0.0`, i.e. off) lets trust in a
  source drift toward the agent's observed agreement with that source each
  time a `HEAR` memory is processed. `social_update_trust_on_rejection`
  controls whether that drift still happens for memories rejected by the
  confidence bound.

See [`docs/config.md`](config.md#socialconfidence_bound)
for the exact schema and defaults.

### Network

The world maintains a directed social graph:

```python
self.network: dict[int, list[int]]
```

If `j` appears in `network[i]`, then agent `i` can directly send information to
agent `j`.

The current network generator is intentionally simple:

- random directed edges
- bounded out-degree
- no explicit community structure
- no guarantee of reciprocity

This is a placeholder topology intended for prototyping.

---

## Information Channels

### Observation

Observation is **world-driven**, not chosen as an intentional action. It is
modeled as a two-stage pipeline: the world emits observation *events*, and
agents may notice and encode them.

**Stage 1 — world emits events.** Each tick, the world emits two kinds of
observation events, each carrying a set of `visible_agent_ids`:

- **Private events** preserve per-agent behavior: each agent independently gets
  a private observation opportunity with probability `world.private_event_rate`
  (a *per-agent per-tick* rate), visible only to that agent.
- **Global events** represent shared world incidents: with per-tick probability
  `world.global_event_rate`, the world emits one event visible to *every* agent.

Event evidence is grounded in objective truth plus observation noise:

```python
base = float(world.truths[claim_id])
noise = world.rng.gauss(0, world.noise[MemoryType.OBSERVE])
evidence = clamp(base + noise)
```

**Stage 2 — agents notice and encode.** Each visible agent independently decides
whether it notices the event (with probability `observation_attention`) and, if
so, encodes it into a subjective `OBSERVE` memory by applying its perceptual
bias:

```python
encoded = clamp(event.evidence + agent.observation_bias)
```

A global event may be visible to all agents but is not necessarily noticed by all
of them. Perceptual noise is applied only once (during event generation) to
avoid double-counting observation noise.

The expected number of observation memories per tick from private events is:

```text
(number of agents) × private_event_rate × observation_attention
```

Interpretation:

- observation models ambient, passive exposure to truth-relevant evidence
- the world controls how often opportunities occur; the agent controls how often
  this kind of mind notices them
- observation is less targeted than verification
- observation provides a truth-seeking force in the simulation

### Verification

Verification is an **intentional action** chosen by the agent.

When an agent verifies a claim, it generates a new verification memory using
objective truth plus verification noise:

```python
base = float(world.truths[claim_id])
noise = world.rng.gauss(0, world.noise[MemoryType.VERIFY])
evidence = clamp(base + noise)
```

Interpretation:

- verification is an active attempt to truth-check a claim
- it is usually modeled as more reliable than passive observation
- it carries a higher action cost than idle and targeted communication

### Hearing

Hearing is generated when one agent communicates or broadcasts a claim to
another.

Heard evidence is based on the sender's current belief plus social noise:

```python
base = world.get_agent(source).beliefs[claim_id]
noise = world.rng.gauss(0, world.noise[MemoryType.HEAR])
evidence = clamp(base + noise)
```

Interpretation:

- social transmission reflects what the sender currently believes
- the model does not yet include intentional deception
- misinformation can still arise from noisy perception, noisy communication, and
  incorrect prior beliefs

---

## Agent Decision Model

Each agent evaluates candidate actions and selects the one with the highest
score.

### Candidate actions

For each tick, an agent considers:

- `IDLE`
- `VERIFY(claim_id)` for each claim
- `BROADCAST(claim_id)` for each claim
- `COMMUNICATE(claim_id, neighbor_id)` for each claim and each outgoing neighbor

This is implemented in `generate_candidate_actions(world)`.

### Action scoring

Each action is scored heuristically using the agent's preferences, action costs,
and current epistemic state.

**Helper quantities.** For a claim belief `b`:

```python
confidence = abs(b - 0.5) * 2
uncertainty = 1.0 - confidence
```

Both lie in `[0, 1]`.

**Disagreement.** For claim `c` and neighbor `j`:

```python
disagreement(c, j) = abs(self.beliefs[c] - neighbor.beliefs[c])
```

Local disagreement is the mean disagreement over outgoing neighbors.

**Current scoring rules.**

- **VERIFY** — high score when uncertainty is high:
  ```python
  preference * uncertainty - cost
  ```
- **COMMUNICATE** — high score when the agent is confident and the target
  disagrees:
  ```python
  preference * confidence * disagreement - cost
  ```
- **BROADCAST** — high score when the agent is confident and many local neighbors
  disagree:
  ```python
  preference * confidence * local_disagreement - cost
  ```
- **IDLE** — baseline fallback:
  ```python
  preference - cost
  ```

This is not yet formal expected utility. It is a **one-step heuristic
desirability model**.

### Preferences and costs

Agents store per-action parameters:

```python
self.action_preference: dict[ActionType, float]
self.action_cost: dict[ActionType, float]
```

These allow heterogeneous behavioral styles without changing the action
selection procedure.

In addition to action parameters, each agent carries cognition parameters that
govern perception and learning:

```python
self.profile_name: str            # which agent type this is
self.observation_attention: float # P(notice an observation event)
self.observation_bias: float      # systematic perceptual bias when encoding
self.default_trust: float         # trust for unseen agents
self.social_confidence_bound: float        # max distance for HEAR to update belief
self.social_trust_update_rate: float       # rate of dynamic trust adjustment
self.social_update_trust_on_rejection: bool # update trust even when HEAR rejected
self.learning_rate: float         # global plasticity
self.observe_weight: float        # channel weight for OBSERVE
self.hear_weight: float           # channel weight for HEAR
self.verify_weight: float         # channel weight for VERIFY
```

**Agent profiles.** Agents may be instantiated from different profiles. Profiles
define cognition, trust, learning, and action-selection parameters for
subpopulations, letting a single simulation mix agent types such as attentive,
distracted, or skeptical agents. The model treats profiles as construction-time
parameters; once built, each agent carries its own parameters. `World.profile_counts`
reports the realized number of agents per profile, which is useful for verifying
expansion and for per-profile analysis. See [`docs/config.md`](config.md) for the
YAML schema and default values.

---

## Belief Update Model

Beliefs are not updated immediately when events occur. Instead:

1. events create memories
2. memories are stored in the agent
3. the agent periodically processes unprocessed memories

This separation is a core design choice. It is loosely inspired by models of
cognition, where humans do not update their internal understanding directly from
raw events alone, but instead form internal representations of those events based
on their subjective perspective. In this model, memories play that role: they are
the agent's internal record of what was experienced, heard, or verified, and
belief updates operate over those stored representations rather than directly over
the world.

### Memory backlog

Each agent tracks a memory cursor:

```python
self._mem_cursor
```

This indicates the first unprocessed memory.

### Update equation

For a memory with evidence `e`, claim belief `b`, and effective learning rate
`lr`:

```python
b_new = b + lr * (e - b)
```

This is an exponential-moving-average style update toward the new evidence.

### Learning-rate calculation

Learning parameters are stored **per agent**, so different profiles can process
the same evidence differently. The effective learning rate depends on memory
type:

- `OBSERVE`: `learning_rate * observe_weight`
- `VERIFY`: `learning_rate * verify_weight`
- `HEAR`: `learning_rate * hear_weight * trust[source]`, or `0.0` if
  `|evidence - belief| > social_confidence_bound`

Then clamped to `[0, 1]`.

Here `learning_rate` is the agent's global plasticity, the channel weights are
credibility/weighting per source type, and `trust[source]` modulates social
hearing. Unseen sources fall back to the agent's `default_trust`.

After a `HEAR` memory is processed, trust in its source may also be updated
(see [Trust](#trust)) based on `social_trust_update_rate` and
`social_update_trust_on_rejection` — independently of whether the memory was
accepted for belief updating.

With the default parameters (see [config.md](config.md)) verification is
strongest, observation is moderate, and social hearing is weakest and
trust-modulated.

---

## Social Telemetry

Telemetry measures what each social message did. It only observes: it draws no
random numbers and nothing in the kernel reads it back.

Every message is processed in the tick it is delivered, so there is no separate
delivery count. Bounded confidence is the only reason a message is rejected.

### Message records

Each processed message produces a `HearRecord` with the sender, receiver, claim,
action type, the sender's belief before noise, the evidence received after
noise, and the recipient's belief and trust before and after. It also provides:

- `accepted`: whether the received evidence was within the confidence bound. An
  accepted message can still leave the belief unchanged.
- `accepted_without_noise`: the same test on the sender's belief before noise.
- `effective_learning_rate`: the rate applied, or `None` if rejected.
- `belief_delta`, `trust_delta`: signed changes.
- `truth_error_reduction(truth)`: how much closer to the truth the recipient
  moved. Negative means further away.

Records are not kept by default, since they grow with the number of messages.
To keep them, for example to load into a DataFrame:

```python
from dataclasses import asdict

result = execute_run(
    RunRequest(config_path="configs/default.yaml", steps=300, keep_hear_records=True)
)
rows = [asdict(record) for record in result.hear_records]
```

`asdict` includes the stored fields only, not the deltas or the truth error
reduction. Records stay in memory; `simlab-run` does not write them to disk.

### Per-tick fields

These are always recorded, in `TelemetryRow` and `trajectory.csv`. They are
counts and sums, so rates and means can be computed over any period.

| Field | Meaning |
| --- | --- |
| `num_hear_processed` | Messages processed (equal to messages delivered) |
| `num_hear_accepted`, `num_hear_rejected` | Messages by outcome |
| `num_hear_belief_changed` | Messages that moved a belief |
| `hear_abs_delta_sum` | Sum of absolute belief changes |
| `num_hear_truth_improving`, `num_hear_truth_worsening` | Messages that moved the recipient closer to, or further from, the truth |
| `hear_truth_error_reduction_sum` | Sum of signed truth error reductions |
| `num_hear_noise_enabled_acceptance` | Accepted only because of hearing noise |
| `num_hear_noise_prevented_acceptance` | Rejected only because of hearing noise |
| `num_trust_updates` | Nonzero trust changes; repeats of one relationship count separately |
| `trust_abs_delta_sum`, `trust_delta_sum` | Sums of absolute and signed trust changes |
| `max_abs_trust_delta` | Largest single absolute trust change |
| `trust_variance_within`, `trust_variance_between` | See [Trust variance](#trust-variance) |

The noise counts compare single decisions with the recipient's belief held
fixed. They do not say how a whole run would have gone without noise.

### Trust variance

`trust_std` pools every trust value, which mixes two kinds of variation. The
variance fields separate them:

- `trust_variance_within`: how differently an agent trusts its own sources
- `trust_variance_between`: how much agents differ in their average trust

With `n_i` entries, mean `mu_i` and variance `var_i` for agent `i`, and `N`
entries with mean `mu` overall:

```text
within  = sum(n_i * var_i) / N
between = sum(n_i * (mu_i - mu)^2) / N
trust_std^2 = within + between
```

Both are population variances, in squared trust units. Agents count in
proportion to their number of entries, as they do in `trust_std`.

Only realized entries count: those created when an agent accepts a message from
a source or updates its trust in it. Agents with none are excluded, an agent
with one contributes nothing to `within`, and both fields are `0.0` when no
entries exist.

---

## Current Model Behavior

Qualitatively, the current system exhibits the following patterns:

- agents tend to verify when uncertain
- agents tend to communicate when confident and neighbors disagree
- passive observations provide a truth-seeking background process
- in many runs, the system settles into a low-incentive equilibrium where most
  agents choose `IDLE`

This appears to happen when:

- uncertainty becomes low enough that verification is not worth the cost
- local disagreement becomes low enough that communication/broadcast are not
  worth the cost
- residual noise prevents perfect convergence

This is an emergent equilibrium of the current heuristic scoring model, not a
guaranteed or intended property of all future versions.

---

## Current Limitations

The current kernel intentionally leaves many things simple.

Not yet modeled:

- intentional deception or lying
- changing network topology
- community-structured graphs
- multi-step planning or expected utility
- claim salience or per-claim attention allocation
- wider-reaching world events (localized clusters, shocks, campaigns)
- agent-specific perceptual noise (only systematic bias is modeled today)
- memory decay or forgetting
- action budgets / cooldowns / fatigue
- no explicit runtime constraints such as latency, compute budgets, or scheduling
  policies

These are candidate future extensions, but were deferred in favor of stabilizing
the current abstraction layer.
