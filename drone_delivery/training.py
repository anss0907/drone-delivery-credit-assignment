"""Collect rollouts, train all three methods, and report evaluation metrics."""

from dataclasses import dataclass, field
from time import perf_counter
import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .environments import ACTION_COUNT, MOVES

METHODS = ("shared", "difference", "coma")


def network(inputs, outputs, hidden):
    """Build the MLP used by Trainer for actors, critics, and target critics."""
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def returns(rewards, next_values, gamma, trace):
    """Build finite-horizon TD(lambda) targets and difference returns for Trainer.update."""
    targets = torch.empty_like(rewards)
    future = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        future = rewards[:, t] + gamma * ((1 - trace) * next_values[:, t] + trace * future)
        targets[:, t] = future
    return targets


def next_step(values):
    """Shift critic values for Trainer.update and append a zero terminal bootstrap."""
    return torch.cat((values[:, 1:], torch.zeros_like(values[:, :1])), dim=1)


def policy_average(probabilities, alternatives):
    """Compute the baseline shared by the Dr.Reinforce and COMA update logic."""
    return (probabilities * alternatives).sum(dim=-1)


def rollout_mask(episodes):
    """Mark real transitions so terminal padding never affects the losses."""
    lengths = torch.tensor([len(episode.actions) for episode in episodes])
    return torch.arange(int(lengths.max()))[None, :] < lengths[:, None]


def pad_field(episodes, width, field, fill=0):
    """Batch one rollout field, using legal dummy actions for mask padding."""
    values = [np.asarray(getattr(episode, field)) for episode in episodes]
    shape = (len(values), width, *values[0].shape[1:])
    padded = np.full(shape, fill, dtype=values[0].dtype)
    for index, value in enumerate(values):
        padded[index, :len(value)] = value
    return torch.from_numpy(padded)


@dataclass
class Episode:
    """Record one rollout for Trainer.update and metrics aggregation."""

    observations: list
    states: list
    masks: list
    actions: list
    rewards: list
    difference: list
    layout_seed: int
    delivery_events: list[tuple[int, int]] = field(default_factory=list)
    entropy_sum: float = 0.0
    normalized_entropy_sum: float = 0.0
    idle_actions: int = 0
    active_steps: int = 0
    discounted_return: float = 0.0
    team_return: float = 0.0
    queries: int = 0
    heavy_deliveries: int = 0
    heavy_pickups: int = 0

    def summary(self, config, coordination):
        """Return episode outcomes and behavior diagnostics for the CSV logger."""
        steps = [step for step, _ in self.delivery_events]
        deliveries = len(steps)
        active_actions = self.active_steps * config.drones
        quota_step = steps[config.parcels - 1] if deliveries >= config.parcels else None
        return dict(
            layout_seed=self.layout_seed, episode_steps=self.active_steps if coordination else config.horizon,
            active_steps=self.active_steps, deliveries=deliveries,
            **(dict(light_deliveries=deliveries - self.heavy_deliveries,
                    heavy_deliveries=self.heavy_deliveries, heavy_pickups=self.heavy_pickups)
               if coordination else {}),
            team_return=self.team_return, discounted_return=self.discounted_return,
            any_delivery=int(deliveries > 0), delivery_quota_reached=int(quota_step is not None),
            first_delivery_step=steps[0] if steps else None,
            completion_step=quota_step,
            mean_delivery_step=float(np.mean(steps)) if steps else None,
            completion_step_capped=quota_step if quota_step is not None else config.horizon,
            policy_entropy=self.entropy_sum / active_actions if active_actions else None,
            normalized_entropy=self.normalized_entropy_sum / active_actions if active_actions else None,
            idle_rate=self.idle_actions / active_actions if active_actions else None,
            simulator_queries=self.queries,
            delivery_events=json.dumps(self.delivery_events, separators=(",", ":")),
            **{f"drone_{i + 1}_deliveries": sum(drone == i + 1 for _, drone in self.delivery_events)
               for i in range(config.drones)},
        )


def aggregate(episodes, config, prefix, coordination):
    """Reduce completed episode records to one training or evaluation checkpoint."""
    summaries = [episode.summary(config, coordination) for episode in episodes]
    names = {
        "deliveries": "deliveries",
        **({name: name for name in ("light_deliveries", "heavy_deliveries", "heavy_pickups")}
           if coordination else {}),
        "team_return": "team_return",
        "discounted_return": "discounted_return",
        "any_delivery_rate": "any_delivery",
        "success_rate": "delivery_quota_reached",
        "mean_first_delivery_step": "first_delivery_step",
        "mean_completion_step": "completion_step",
        "mean_delivery_step": "mean_delivery_step",
        "mean_completion_step_capped": "completion_step_capped",
        "policy_entropy": "policy_entropy",
        "normalized_entropy": "normalized_entropy",
        "idle_rate": "idle_rate",
    }
    names.update({f"drone_{i + 1}_deliveries": f"drone_{i + 1}_deliveries"
                  for i in range(config.drones)})
    result = {f"{prefix}_episodes": len(summaries)}
    for target, source in names.items():
        values = [row[source] for row in summaries if row[source] is not None]
        result[f"{prefix}_{target}"] = float(np.mean(values)) if values else None
    for metric in ("deliveries", "team_return"):
        result[f"{prefix}_{metric}_std"] = (
            float(np.std([row[metric] for row in summaries], ddof=1))
            if len(summaries) >= 2 else None
        )
    return result


class Trainer:
    """Run shared rollouts and central-V, Dr.Reinforce, or COMA updates for the CLI."""

    def __init__(self, method: str, config, seed: int, grid_type):
        """Initialize the seeded policy, optional critic, and optimizers used by metrics."""
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.seed = seed
        self.config = config
        self.grid = grid_type(config)
        self.coordination = self.grid.ends_on_delivery
        self.layouts = random.Random(seed)
        torch.set_num_threads(config.torch_threads)
        torch.manual_seed(seed)
        self.actions_rng = torch.Generator().manual_seed(seed)
        obs, state = self.grid.features(self.grid.reset(seed))
        self.actor = network(obs.shape[-1], ACTION_COUNT, config.hidden_size)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic = None
        if method != "difference":
            inputs = len(state)
            outputs = 1
            if method == "coma":
                # Match the RNG draw order of the saved paper-style experiments.
                inputs += config.drones * (ACTION_COUNT + 1)
                outputs = ACTION_COUNT
            self.critic = network(inputs, outputs, config.hidden_size)
            self.target = network(inputs, outputs, config.hidden_size)
            self.target.load_state_dict(self.critic.state_dict())
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)

    def policy(self, obs, masks):
        """Create the masked actor distribution for rollouts, updates, and replay."""
        logits = self.actor(obs).masked_fill(~masks, -torch.inf)
        return torch.distributions.Categorical(logits=logits)

    @torch.no_grad()
    def episode(self, seed, training, *, start_step=0, report_step=None):
        """Collect an on-policy batch item or evaluate a frozen actor for metrics."""
        state = self.grid.reset(seed)
        episode = Episode([], [], [], [], [], [], seed)
        generator = self.actions_rng if training else torch.Generator().manual_seed(seed)
        recurrent = self.method == "coma"
        hidden = None
        if recurrent:
            previous = torch.zeros(self.config.drones, ACTION_COUNT)
        for _ in range(self.config.horizon):
            obs, global_state = self.grid.features(state)
            masks = self.grid.legal(state)
            obs_tensor = torch.from_numpy(obs)
            mask_tensor = torch.from_numpy(masks)
            if recurrent:
                inputs = torch.cat((obs_tensor, previous, self.identities), dim=-1)
                logits, hidden = self.actor(inputs.unsqueeze(1), hidden)
                policy = self.bounded_policy(logits.squeeze(1), mask_tensor)
            else:
                policy = self.policy(obs_tensor, mask_tensor)
            action = torch.multinomial(policy.probs, 1, generator=generator).squeeze(-1)
            actions = tuple(action.tolist())
            successor, deliveries = self.grid.step(state, actions)
            reward = self.grid.team_reward(state, successor, deliveries)
            episode.team_return += reward
            episode.discounted_return += self.config.gamma ** state.time * reward
            if recurrent or self.grid.active(state):
                episode.active_steps += 1
                entropy = policy.entropy()
                episode.entropy_sum += entropy.sum().item()
                legal_counts = torch.from_numpy(masks.sum(axis=-1))
                max_entropy = legal_counts.clamp_min(2).log()
                episode.normalized_entropy_sum += (entropy / max_entropy).sum().item()
                episode.idle_actions += actions.count(len(MOVES) - 1)
            if self.coordination:
                episode.heavy_deliveries += successor.heavy_delivered
                episode.heavy_pickups += bool(successor.carriers and not state.carriers)
            episode.delivery_events.extend(
                (successor.time, drone) for drone in self.grid.delivery_agents(state, successor))
            if training:
                previous_potential = self.grid.potential(state) if self.config.shaping_weight else 0.0
                reward = self.grid.training_reward(state, successor, deliveries, previous_potential)
                episode.observations.append(obs)
                episode.states.append(global_state)
                episode.masks.append(masks)
                episode.actions.append(actions)
                episode.rewards.append(reward)
                if self.method == "difference":
                    alternatives = torch.zeros_like(policy.probs)
                    for i, legal in enumerate(masks):
                        for u in np.flatnonzero(legal):
                            if u == actions[i]:
                                alternatives[i, u] = reward
                                continue
                            changed = actions[:i] + (u,) + actions[i + 1:]
                            counterfactual, count = self.grid.step(state, changed)
                            alternatives[i, u] = self.grid.training_reward(
                                state, counterfactual, count, previous_potential)
                            episode.queries += 1
                    episode.difference.append((reward - policy_average(
                        policy.probs, alternatives)).numpy())
            if recurrent:
                previous = F.one_hot(action, ACTION_COUNT).float()
            state = successor
            if report_step is not None:
                report_step(start_step + state.time)
            if self.coordination and not self.grid.active(state):
                break
        return episode

    def update(self, episodes, batch):
        """Update Shared or Dr.Reinforce from the collected rollouts."""
        if self.method == "coma":
            raise ValueError("COMA requires the paper-style trainer.")
        valid = rollout_mask(episodes)
        obs, masks, actions = (
            pad_field(episodes, valid.shape[1], field, fill=field == "masks")
            for field in ("observations", "masks", "actions")
        )
        policy = self.policy(obs, masks)
        cfg = self.config
        critic_loss = None

        if self.method == "difference":
            difference = pad_field(episodes, valid.shape[1], "difference")
            weights = returns(difference, torch.zeros_like(difference), cfg.gamma, 1)
            discounts = cfg.gamma ** torch.arange(valid.shape[1], dtype=weights.dtype)
            weights = weights * discounts[None, :, None]
        else:
            states = pad_field(episodes, valid.shape[1], "states")
            rewards = pad_field(episodes, valid.shape[1], "rewards").float()
            def advantage(values):
                """Compute the common team TD error for the shared actor."""
                return (rewards + cfg.gamma * next_step(values * valid) - values).unsqueeze(-1)

            with torch.no_grad():
                target_values = self.target(states).squeeze(-1)
                targets = returns(rewards, next_step(target_values * valid), cfg.gamma, cfg.td_lambda)

            # Every sample is used once in both schedules. Reverse-time takes one
            # optimizer step per timestep across all episodes in the batch.
            reverse = cfg.critic_schedule == "reverse-time"
            time_slices = reversed(range(states.size(1))) if reverse else [slice(None)]
            losses = []
            for t in time_slices:
                values = self.critic(states[:, t]).squeeze(-1)
                if not reverse:
                    with torch.no_grad():
                        weights = advantage(values)
                loss = F.mse_loss(values[valid[:, t]], targets[:, t][valid[:, t]])
                self.critic_opt.zero_grad()
                loss.backward()
                self.critic_opt.step()
                losses.append(loss.item())
            critic_loss = sum(losses) / len(losses)
            if reverse:
                with torch.no_grad():
                    weights = advantage(self.critic(states).squeeze(-1))
            if batch % cfg.target_sync_batches == 0:
                self.target.load_state_dict(self.critic.state_dict())

        detached_weights = weights.detach()
        policy_loss = -(policy.log_prob(actions) * detached_weights)[valid].mean()
        entropy = policy.entropy()[valid].mean()
        loss = policy_loss - cfg.entropy_weight * entropy
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        return dict(actor_loss=loss.item(), policy_loss=policy_loss.item(),
                    update_entropy=entropy.item(), critic_loss=critic_loss,
                    actor_weight_mean=detached_weights[valid].mean().item(),
                    actor_weight_rms=detached_weights[valid].square().mean().sqrt().item())

    def metrics(self, record_episode=None, report_step=None):
        """Yield checkpoints and optionally report episode rows and training steps to the CLI."""
        steps = queries = total_episodes = eval_steps = total_eval_episodes = 0
        training_seconds = evaluation_seconds = 0.0
        diagnostics = ("actor_loss", "policy_loss", "update_entropy", "critic_loss",
                       "actor_weight_mean", "actor_weight_rms")
        step_interval = getattr(self.config, "evaluate_every_steps", None)
        next_evaluation = step_interval
        for batch in range(self.config.batches + 1):
            updates = dict.fromkeys(diagnostics)
            episodes = []
            evaluations = []
            if batch:
                train_started = perf_counter()
                for _ in range(self.config.episodes_per_batch):
                    episode = self.episode(self.layouts.randrange(2**63), training=True,
                                           start_step=steps, report_step=report_step)
                    episodes.append(episode)
                    steps += episode.active_steps if self.coordination else self.config.horizon
                total_episodes += len(episodes)
                queries += sum(ep.queries for ep in episodes)
                updates = self.update(episodes, batch)
                training_seconds += perf_counter() - train_started
            due = steps >= next_evaluation if step_interval else batch % self.config.evaluate_every == 0
            if batch == 0 or due or batch == self.config.batches:
                if step_interval:
                    next_evaluation = (steps // step_interval + 1) * step_interval
                eval_started = perf_counter()
                evaluations = [self.episode(seed, training=False)
                               for seed in self.config.evaluation_seeds]
                evaluation_seconds += perf_counter() - eval_started
                total_eval_episodes += len(evaluations)
                eval_steps += (sum(episode.active_steps for episode in evaluations) if self.coordination
                               else len(evaluations) * self.config.horizon)
            identifiers = dict(method=self.method, seed=self.seed, batch=batch,
                               training_steps=steps)
            if record_episode is not None:
                for phase, records in (("train", episodes), ("eval", evaluations)):
                    for index, episode in enumerate(records, start=1):
                        record_episode(dict(**identifiers, phase=phase, episode_index=index,
                                            **episode.summary(self.config, self.coordination)))
            yield dict(**identifiers, training_episodes=total_episodes,
                       evaluation_episodes=total_eval_episodes, evaluation_steps=eval_steps,
                       simulator_queries=queries, training_seconds=training_seconds,
                       evaluation_seconds=evaluation_seconds, **updates,
                       **aggregate(episodes, self.config, "train", self.coordination),
                       **aggregate(evaluations, self.config, "eval", self.coordination))


# Settings from Foerster et al., Appendix B. Task budgets come from the CLI.
PAPER_SETTINGS = dict(
    hidden_size=128, gamma=0.99, td_lambda=0.8, actor_lr=0.0005,
    critic_lr=0.0005, entropy_weight=0.0, critic_schedule="reverse-time",
)
RMSPROP_ALPHA = 0.99
TARGET_UPDATE_STEPS = 150
EPSILON_START = 0.5
EPSILON_END = 0.02
EPSILON_ANNEAL = 750


class RecurrentActor(nn.Module):
    """Encode each drone's observations, previous action and identity."""

    def __init__(self, observations, drones, hidden):
        """Build the shared recurrent actor used in rollout and training."""
        super().__init__()
        self.input = nn.Linear(observations + ACTION_COUNT + drones, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, ACTION_COUNT)

    def forward(self, inputs, hidden=None):
        """Return logits for a sequence and the updated hidden state."""
        features, hidden = self.gru(self.input(inputs).relu(), hidden)
        return self.output(features), hidden


class PaperCOMATrainer(Trainer):
    """Provide the COMA update while reusing the selected trainer's metrics."""

    def __init__(self, method, config, seed, grid_type):
        """Reuse the existing seeded setup and install the paper-style networks."""
        super().__init__(method, config, seed, grid_type)
        observations, state = self.grid.features(self.grid.reset(seed))
        self.actor = RecurrentActor(observations.shape[-1], config.drones, config.hidden_size)
        critic_size = len(state) + observations.shape[-1] + config.drones * (ACTION_COUNT + 1)
        self.critic = network(critic_size, ACTION_COUNT, config.hidden_size)
        self.target = network(critic_size, ACTION_COUNT, config.hidden_size)
        self.target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.RMSprop(self.actor.parameters(), lr=config.actor_lr,
                                           alpha=RMSPROP_ALPHA)
        self.critic_opt = torch.optim.RMSprop(self.critic.parameters(), lr=config.critic_lr,
                                            alpha=RMSPROP_ALPHA)
        self.critic_updates = 0
        self.completed_batches = 0
        self.identities = torch.eye(config.drones)

    def epsilon(self):
        """Anneal the action probability floor by training cycle, as in Appendix B."""
        fraction = min(self.completed_batches / EPSILON_ANNEAL, 1.0)
        return EPSILON_START + fraction * (EPSILON_END - EPSILON_START)

    def bounded_policy(self, logits, masks):
        """Mix masked softmax with uniform exploration over legal actions."""
        probs = logits.masked_fill(~masks, -torch.inf).softmax(-1)
        epsilon = self.epsilon()
        return torch.distributions.Categorical(
            probs=(1 - epsilon) * probs + epsilon * masks / masks.sum(-1, keepdim=True))

    def update(self, episodes, batch):
        """Fit TD-lambda action values backward, then update the recurrent actor."""
        cfg = self.config
        valid = rollout_mask(episodes)
        width = valid.shape[1]
        observations = pad_field(episodes, width, "observations")
        states = pad_field(episodes, width, "states")
        masks = pad_field(episodes, width, "masks", fill=True)
        actions = pad_field(episodes, width, "actions")
        rewards = pad_field(episodes, width, "rewards").float()
        encoded = F.one_hot(actions, ACTION_COUNT).float()
        ids = self.identities.expand(*actions.shape, cfg.drones)
        # The focal action is represented by the output index, so mask it from the input.
        teammates = encoded.unsqueeze(-3) * (1 - self.identities[..., None])
        critic_inputs = torch.cat((states.unsqueeze(-2).expand(-1, -1, cfg.drones, -1),
                                   observations, teammates.flatten(-2), ids), dim=-1)
        with torch.no_grad():
            # Padding is outside the episode. The last real transition bootstraps from zero.
            bootstrap = self.target(critic_inputs).gather(-1, actions[..., None]).squeeze(-1)
            targets = returns(rewards[..., None].expand_as(bootstrap),
                              next_step(bootstrap * valid[..., None]), cfg.gamma, cfg.td_lambda)
        losses = []
        for t in range(width - 1, -1, -1):
            rows = valid[:, t]
            chosen = self.critic(critic_inputs[rows, t]).gather(
                -1, actions[rows, t, :, None]).squeeze(-1)
            loss = F.mse_loss(chosen, targets[rows, t])
            self.critic_opt.zero_grad()
            loss.backward()
            self.critic_opt.step()
            losses.append(loss.item())
            self.critic_updates += 1
            if self.critic_updates % TARGET_UPDATE_STEPS == 0:
                self.target.load_state_dict(self.critic.state_dict())
        # Rebuild the same observation/action history used to sample the rollout.
        previous = torch.cat((torch.zeros_like(encoded[:, :1]), encoded[:, :-1]), dim=1)
        actor_inputs = torch.cat((observations, previous, ids), dim=-1).transpose(1, 2)
        logits, _ = self.actor(actor_inputs.flatten(0, 1))
        logits = logits.reshape(len(episodes), cfg.drones, width, ACTION_COUNT).transpose(1, 2)
        policy = self.bounded_policy(logits[valid], masks[valid])
        with torch.no_grad():
            alternatives = self.critic(critic_inputs[valid])
            chosen = alternatives.gather(-1, actions[valid].unsqueeze(-1)).squeeze(-1)
            weights = chosen - (policy.probs * alternatives).sum(-1)
        loss = -(policy.log_prob(actions[valid]) * weights).mean()
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        self.completed_batches = batch
        return dict(actor_loss=loss.item(), policy_loss=loss.item(),
                    update_entropy=policy.entropy().mean().item(),
                    critic_loss=sum(losses) / len(losses),
                    actor_weight_mean=weights.mean().item(),
                    actor_weight_rms=weights.square().mean().sqrt().item())
