# 파일 이름: main_ppo_hierarchical.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import time
import os
import gym
from gym import spaces
from collections import deque
import matplotlib.pyplot as plt
import pandas as pd


# --- 1. 환경 정의 (이전과 동일) ---
class GridEnv(gym.Env):
    # ... (이전 답변의 GridEnv 클래스 코드를 여기에 붙여넣습니다.)
    def __init__(self, grid_rows=5, grid_cols=5):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(12)
        self.reset()

    def reset(self):
        self.yellow_block = {'row1': 0, 'col1': 0, 'row2': 1, 'col2': 0}
        self.gray_blocks = [
            {'row1': 0, 'col1': 2, 'row2': 0, 'col2': 2},
            {'row1': 3, 'col1': 0, 'row2': 3, 'col2': 1},
            {'row1': 3, 'col1': 3, 'row2': 3, 'col2': 4},
            {'row1': 4, 'col1': 2, 'row2': 4, 'col2': 2},
        ]
        self._initial_gray_blocks = [b.copy() if b else None for b in self.gray_blocks]
        self.done = False
        self.num_interactions = 0
        self.max_steps = 150
        self.current_step = 0
        return self._get_obs()

    def _get_obs(self):
        obs = np.zeros((2, self.grid_rows, self.grid_cols), dtype=np.float32)
        y = self.yellow_block
        obs[0, y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = 1.0
        for block in self.gray_blocks:
            if block:
                obs[1, block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = 1.0
        return obs

    def step(self, action):
        if self.done:
            return self._get_obs(), 0.0, True, {'success': True}

        info = {'success': False, 'interaction_type': 'none'}
        self.current_step += 1
        reward = -0.001

        if 0 <= action <= 3:
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
            dr, dc = direction_map[action]
            nxt_block = block_moved(self.yellow_block, dr, dc)
            if not self._is_in_bounds(nxt_block) or self._check_overlap(nxt_block, self.gray_blocks) is not None:
                reward -= 0.1
            else:
                self.yellow_block = nxt_block
        elif 4 <= action <= 11:
            interaction_type = self._handle_interaction(action)
            info['interaction_type'] = interaction_type
            if interaction_type == 'relocated':
                reward -= 1.0
            elif interaction_type == 'removed':
                reward -= 2.0
            else:
                reward -= 0.2

        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True;
            reward += 0.0;
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True

        return self._get_obs(), reward, self.done, info

    def _handle_interaction(self, action):
        is_remove_action = action >= 8
        direction_idx = action - 8 if is_remove_action else action - 4
        target_idx, target_block = self._find_target_in_direction(direction_idx)
        if not target_block: return 'failed'
        if is_remove_action:
            self.gray_blocks[target_idx] = None
            self.num_interactions += 2
            return 'removed'
        else:  # Relocate
            static_obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if
                                                      i != target_idx and b]
            relocation_result = self._find_strategic_relocation(target_block, target_block, static_obstacles)
            if relocation_result:
                self.gray_blocks[target_idx] = relocation_result[0]
                self.num_interactions += 1
                return 'relocated'
        return 'failed'

    def get_num_gray_blocks(self):
        return len(self._initial_gray_blocks)

    def _find_target_in_direction(self, direction_idx):
        vh = self._get_virtual_horizontal(self.yellow_block)
        vv = self._get_virtual_vertical(self.yellow_block)
        direction_map = {0: 'up', 1: 'down', 2: 'left', 3: 'right'}
        action_direction = direction_map[direction_idx]
        for idx, block in enumerate(self.gray_blocks):
            if not block: continue
            if self._is_overlap(block, vh) or self._is_overlap(block, vv):
                block_center_y = (block['row1'] + block['row2']) / 2
                yellow_center_y = (self.yellow_block['row1'] + self.yellow_block['row2']) / 2
                block_center_x = (block['col1'] + block['col2']) / 2
                yellow_center_x = (self.yellow_block['col1'] + self.yellow_block['col2']) / 2
                if action_direction == 'up' and block_center_y < yellow_center_y: return idx, block
                if action_direction == 'down' and block_center_y > yellow_center_y: return idx, block
                if action_direction == 'left' and block_center_x < yellow_center_x: return idx, block
                if action_direction == 'right' and block_center_x > yellow_center_x: return idx, block
        return None, None

    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        for block in self.gray_blocks:
            if block: grid[block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear')
        for row in grid: print(' '.join(row))
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")

    def close(self):
        pass

    def _get_virtual_horizontal(self, block):
        return {'row1': max(0, block['row1'] - 1), 'col1': block['col1'],
                'row2': min(self.grid_rows - 1, block['row2'] + 1), 'col2': block['col2']}

    def _get_virtual_vertical(self, block):
        return {'row1': block['row1'], 'col1': max(0, block['col1'] - 1), 'row2': block['row2'],
                'col2': min(self.grid_cols - 1, block['col2'] + 1)}

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and 0 <= block['col1'] <= block[
            'col2'] < self.grid_cols)

    def _check_overlap(self, block, block_list):
        for idx, b in enumerate(block_list):
            if b and not (block['col2'] < b['col1'] or block['col1'] > b['col2'] or block['row2'] < b['row1'] or block[
                'row1'] > b['row2']): return idx
        return None

    def _is_overlap(self, a, b):
        return not (a['col2'] < b['col1'] or a['col1'] > b['col2'] or a['row2'] < b['row1'] or a['row1'] > b['row2'])

    def _find_strategic_relocation(self, block_to_move, space_to_clear, static_obstacles):
        queue = deque([(block_to_move, 0)]);
        visited = set([(block_to_move['row1'], block_to_move['col1'])])
        static_occupied = set()
        for obs in static_obstacles:
            for r in range(obs['row1'], obs['row2'] + 1):
                for c in range(obs['col1'], obs['col2'] + 1): static_occupied.add((r, c))
        candidate_locations = []
        while queue:
            current_block, moves = queue.popleft()
            if not self._is_overlap(current_block, space_to_clear) or (
                    current_block['row1'] == space_to_clear['row1'] and current_block['col1'] == space_to_clear[
                'col1']):
                strategic_score = (self.grid_cols - 1 - current_block['col2']) + min(current_block['row1'],
                                                                                     self.grid_rows - 1 - current_block[
                                                                                         'row2'])
                final_score = moves - strategic_score * 0.5
                candidate_locations.append((final_score, current_block, moves))
            if moves > 5: continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_block_pos = block_moved(current_block, dr, dc)
                if (next_block_pos['row1'], next_block_pos['col1']) in visited: continue
                if not self._is_in_bounds(next_block_pos): continue
                next_occupied = set((r, c) for r in range(next_block_pos['row1'], next_block_pos['row2'] + 1) for c in
                                    range(next_block_pos['col1'], next_block_pos['col2'] + 1))
                if not next_occupied.isdisjoint(static_occupied): continue
                visited.add((next_block_pos['row1'], next_block_pos['col1']))
                queue.append((next_block_pos, moves + 1))
        if not candidate_locations: return None
        candidate_locations.sort(key=lambda x: x[0])
        best_candidate = candidate_locations[0]
        return best_candidate[1], best_candidate[2]


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc, 'row2': block['row2'] + dr,
            'col2': block['col2'] + dc}


# --- 2. 모델 정의 (이전과 동일) ---
class PlannerNet(nn.Module):
    # ... (생략) ...
    def __init__(self, input_shape, num_goals):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(input_shape[0], 64, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
        test_tensor = torch.zeros(1, *input_shape)
        with torch.no_grad(): conv_out_size = self.conv(test_tensor).view(1, -1).size(1)
        self.fc = nn.Sequential(nn.Linear(conv_out_size, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_goals)
        self.value_head = nn.Linear(512, 1)

    def forward(self, state):
        x = self.conv(state).view(state.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


class ExecutorNet(nn.Module):
    # ... (생략) ...
    def __init__(self, input_shape, num_actions):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(input_shape[0] + 1, 64, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
        test_tensor = torch.zeros(1, input_shape[0] + 1, input_shape[1], input_shape[2])
        with torch.no_grad(): conv_out_size = self.conv(test_tensor).view(1, -1).size(1)
        self.fc = nn.Sequential(nn.Linear(conv_out_size, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, state_with_goal):
        x = self.conv(state_with_goal).view(state_with_goal.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


# --- 3. PPO 업데이트 로직 클래스 ---
class PPOUpdater:
    # ✨ [핵심 변경] 엔트로피 계수 추가
    def __init__(self, model, optimizer, eps_clip=0.2, K_epochs=4, batch_size=64, entropy_coef=0.01):
        self.model = model
        self.optimizer = optimizer
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.mse_loss = nn.MSELoss()

    def update(self, memory):
        rewards, masks, values, last_value = memory['rewards'], memory['masks'], memory['values'], memory['last_value']
        returns = compute_gae(rewards, masks, values, last_value)

        states = torch.cat(memory['states'])
        actions = torch.stack(memory['actions'])
        old_log_probs = torch.stack(memory['log_probs']).detach()
        returns = torch.tensor(returns, dtype=torch.float32)
        advantages = (returns - torch.tensor(values)).detach()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.K_epochs):
            for i in range(0, len(states), self.batch_size):
                mb_states = states[i:i + self.batch_size]
                mb_actions = actions[i:i + self.batch_size]
                mb_advantages = advantages[i:i + self.batch_size]
                mb_returns = returns[i:i + self.batch_size]
                mb_old_log_probs = old_log_probs[i:i + self.batch_size]

                logits, values = self.model(mb_states)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(mb_actions)
                # ✨ [핵심 변경] 엔트로피 계산
                entropy = dist.entropy().mean()

                ratio = (new_log_probs - mb_old_log_probs).exp()
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * mb_advantages

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = self.mse_loss(values.squeeze(), mb_returns)

                # ✨ [핵심 변경] 최종 손실 함수에 엔트로피 항 추가
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()


def compute_gae(rewards, masks, values, last_value, gamma=0.99, lam=0.95):
    # ... (생략) ...
    values = values + [last_value]
    gae = 0;
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * lam * masks[step] * gae
        returns.insert(0, gae + values[step])
    return returns


# --- 4. 메인 학습 로직 ---
def train_hrl():
    env = GridEnv(grid_rows=5, grid_cols=6)
    device = torch.device("cpu")

    num_goals = env.get_num_gray_blocks() + 1
    # ✨ [핵심 변경] 엔트로피 계수를 PPOUpdater에 전달
    planner = PlannerNet(env.observation_space.shape, num_goals).to(device)
    planner_optimizer = optim.Adam(planner.parameters(), lr=1e-4)
    planner_updater = PPOUpdater(planner, planner_optimizer, batch_size=32, entropy_coef=0.001)

    executor = ExecutorNet(env.observation_space.shape, env.action_space.n).to(device)
    executor_optimizer = optim.Adam(executor.parameters(), lr=3e-4)
    executor_updater = PPOUpdater(executor, executor_optimizer, batch_size=128, entropy_coef=0.01)

    # ... (이하 모든 다른 변수와 로직은 이전 답변과 동일)
    planner_rollout_len = 256
    executor_rollout_len = 1024
    planner_memory = {'states': [], 'actions': [], 'log_probs': [], 'values': [], 'rewards': [], 'masks': [],
                      'last_value': 0.0}
    executor_memory = {'states': [], 'actions': [], 'log_probs': [], 'values': [], 'rewards': [], 'masks': [],
                       'last_value': 0.0}

    state = env.reset()
    total_extrinsic_reward = 0
    episode_count = 0

    recent_rewards = deque(maxlen=100)
    recent_interactions = deque(maxlen=100)
    all_episode_rewards = []
    all_episode_interactions = []

    print("--- 계층적 PPO 학습 시작 ---")

    for total_steps in range(1, 500_001):
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            goal_logits, planner_value = planner(state_tensor)
            goal_dist = Categorical(logits=goal_logits)
            goal = goal_dist.sample()
            planner_log_prob = goal_dist.log_prob(goal)

        planner_memory['states'].append(state_tensor)
        planner_memory['actions'].append(goal)
        planner_memory['log_probs'].append(planner_log_prob)
        planner_memory['values'].append(planner_value.item())

        sub_episode_extrinsic_reward = 0
        for _ in range(10):
            goal_channel = torch.zeros_like(state_tensor[:, :1, :, :])
            if goal < env.get_num_gray_blocks() and env.gray_blocks[goal.item()]:
                b = env.gray_blocks[goal.item()]
                goal_channel[:, :, b['row1']:b['row2'] + 1, b['col1']:b['col2'] + 1] = 1.0

            state_with_goal = torch.cat([state_tensor, goal_channel], dim=1)

            with torch.no_grad():
                action_logits, executor_value = executor(state_with_goal)
                action_dist = Categorical(logits=action_logits)
                action = action_dist.sample()
                executor_log_prob = action_dist.log_prob(action)

            next_state, extrinsic_reward, done, info = env.step(action.item())

            intrinsic_reward = 0.0
            if info['interaction_type'] == 'removed' and goal.item() < env.get_num_gray_blocks() and env.gray_blocks[
                goal.item()] is None:
                intrinsic_reward = 1.0
            elif info['interaction_type'] == 'relocated' and goal.item() < env.get_num_gray_blocks():
                intrinsic_reward = 0.5

            executor_memory['states'].append(state_with_goal)
            executor_memory['actions'].append(action)
            executor_memory['log_probs'].append(executor_log_prob)
            executor_memory['values'].append(executor_value.item())
            executor_memory['rewards'].append(intrinsic_reward)
            executor_memory['masks'].append(1 - int(done))

            sub_episode_extrinsic_reward += extrinsic_reward
            state = next_state
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

            if done:
                episode_count += 1
                final_reward = total_extrinsic_reward + sub_episode_extrinsic_reward
                final_interactions = env.num_interactions
                success_str = "성공" if info.get('success', False) else "실패"
                print(
                    f"에피소드: {episode_count} | 총 보상: {final_reward:.3f} | 상호작용: {final_interactions} | 결과: {success_str}")
                recent_rewards.append(final_reward)
                recent_interactions.append(final_interactions)
                all_episode_rewards.append(final_reward)
                all_episode_interactions.append(final_interactions)
                break

        planner_memory['rewards'].append(sub_episode_extrinsic_reward)
        planner_memory['masks'].append(1 - int(done))

        if done:
            total_extrinsic_reward = 0
            state = env.reset()
        else:
            total_extrinsic_reward += sub_episode_extrinsic_reward

        if len(executor_memory['rewards']) >= executor_rollout_len:
            with torch.no_grad():
                _, last_value = executor(state_with_goal)
            executor_memory['last_value'] = last_value.item()
            executor_updater.update(executor_memory)
            for key in executor_memory: executor_memory[key] = []

        if len(planner_memory['rewards']) >= planner_rollout_len:
            with torch.no_grad():
                _, last_value = planner(state_tensor)
            planner_memory['last_value'] = last_value.item()
            planner_updater.update(planner_memory)
            for key in planner_memory: planner_memory[key] = []

        if total_steps > 0 and total_steps % (planner_rollout_len * 10) == 0:
            avg_reward = np.mean(recent_rewards) if recent_rewards else -1
            avg_interactions = np.mean(recent_interactions) if recent_interactions else -1
            print(
                f"\n--- Step: {total_steps} | 최근 100개 평균 보상: {avg_reward:.2f} | 최근 100개 평균 상호작용: {avg_interactions:.2f} ---\n")

    return planner, executor, all_episode_rewards, all_episode_interactions


if __name__ == '__main__':
    # (이하 그래프 생성 로직은 이전과 동일)
    planner, executor, rewards, interactions = train_hrl()

    print("\n--- 학습 종료, 그래프 생성 ---")

    file_path = './hrl_results/'
    os.makedirs(file_path, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 12))
    fig.tight_layout(pad=5.0)

    axes[0].plot(pd.Series(rewards).rolling(30, min_periods=1).mean())
    axes[0].set_title('HRL Training Rewards (Smoothed)')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Extrinsic Reward')
    axes[0].grid(True)

    axes[1].plot(pd.Series(interactions).rolling(30, min_periods=1).mean(), color='tab:orange')
    axes[1].set_title('HRL Interactions per Episode (Smoothed)')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Interaction Count')
    axes[1].grid(True)

    plt.savefig(os.path.join(file_path, 'HRL_Training_Metrics.png'))
    plt.show()