#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import torch
import numpy as np
import time
from torch import nn

from .ActorCritic import ActorCritic

BETAS = (0.9, 0.999)
GAMMA = 0.98

K_EPOCHS = 30
PPO_CLIP = 0.2
ENT_COEFF = 0.01

LR = 0.0002


class PPO:
    def __init__(self, state_dim, action_dim, model_path, use_gae=False):
        self.lr = LR
        self.betas = BETAS
        self.ppo_clip = PPO_CLIP
        self.ppo_epoch = K_EPOCHS
        self.use_gae = use_gae
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path

        self.device = "cpu"

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR, betas=self.betas)

        if model_path:
            self.policy.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")

        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

    def select_action(self, state, storage, is_train):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action, action_logprobs, value = self.policy_old.forward(state)
        if is_train:
            storage.logprobs.append(action_logprobs)
            storage.values.append(value)
            storage.states.append(state)
            storage.actions.append(action)
        return action.item()

    def get_value(self, state):
        return self.policy_old.critic(state)

    def update(self, storage, state):
        storage.values.pop()
        next_value = self.get_value(state)
        storage.compute_returns(next_value, GAMMA)

        ## UPDATE ##
        episode_policy_loss = 0
        episode_value_loss = 0
        if self.use_gae:
            raise NotImplementedError
        # advantages = (torch.tensor(storage.returns) - torch.tensor(storage.values)).detach()
        # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        old_states = torch.squeeze(torch.stack(storage.states).to(self.device), 1).detach()
        old_actions = torch.squeeze(torch.stack(storage.actions).to(self.device), 1).detach()
        old_action_logprobs = torch.squeeze(torch.stack(storage.logprobs), 1).to(self.device).detach()
        # old_returns = torch.squeeze(torch.stack(storage.returns), 1).to(self.device).detach()
        old_returns = torch.tensor(storage.returns).to(self.device)
        avg_reward = torch.mean(old_returns).item()
        old_returns = (old_returns - old_returns.mean()) / (old_returns.std() + 1e-5)

        for t in range(self.ppo_epoch):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_action_logprobs)
            advantages = old_returns - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.ppo_clip, 1+self.ppo_clip) * advantages
            # Actor loss
            policy_loss = -torch.min(surr1, surr2)
            # Critic loss
            value_loss = 0.5 * (state_values - old_returns).pow(2).mean() - ENT_COEFF * dist_entropy
            loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            episode_policy_loss += policy_loss.mean().detach()
            episode_value_loss += value_loss.mean().detach()

        self.policy_old.load_state_dict(self.policy.state_dict())
        ## UPDATE_END ##

        policy_loss = episode_policy_loss / self.ppo_epoch
        value_loss = episode_value_loss / self.ppo_epoch

        storage.clear_storage()
        print(f"--------------------\n"
            f"Network updated: policy_loss: {policy_loss}, val_loss: {value_loss}\n"
            f"--------------------\n")
        sys.stdout.flush()

        # losses.append([policy_loss.item(), value_loss.item()])
        
        return avg_reward

    def save_model(self, data_path, timestr, postfix = 'latest'):
        if not os.path.exists(data_path):
            os.makedirs(data_path)

        filename = '{}ppo_{}_{}.pth'.format(data_path, timestr, postfix)
        print(f"Saving model at {filename}")
        torch.save(self.policy.state_dict(), filename)

    def export_torch_script(self):
        example = torch.rand(self.state_dim).to(self.device)
        traced_script_module = torch.jit.trace(self.policy.actor, example)
        traced_script_module.save(f"{self.model_path}.traced")