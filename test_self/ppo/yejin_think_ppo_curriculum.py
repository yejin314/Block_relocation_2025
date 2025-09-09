# 파일 이름: main_curriculum.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
import time
import os
from collections import deque
import matplotlib.pyplot as plt
import pandas as pd

# 'environment.py' 파일이 동일한 디렉토리에 있다고 가정합니다.
from environment import GridEnv, block_moved


# --- 1. Actor-Critic 모델 및 PPO 유틸리티 함수 ---

class ActorCritic(nn.Module):
    """PPO 에이전트를 위한 Actor-Critic 신경망 모델"""

    def __init__(self, input_shape, num_actions):
        super(ActorCritic, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU()
        )
        test_tensor = torch.zeros(1, *input_shape)
        with torch.no_grad():
            conv_out_size = self.conv(test_tensor).view(1, -1).size(1)

        self.fc = nn.Sequential(nn.Linear(conv_out_size, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


def compute_gae_and_returns(rewards, masks, values, last_value, gamma=0.99, lam=0.95):
    """GAE(Generalized Advantage Estimation)와 Returns를 계산합니다."""
    values = values + [last_value]
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * lam * masks[step] * gae
        returns.insert(0, gae + values[step])
    return returns


# --- 2. PPO 학습 함수 ---

def train_ppo(env, model, optimizer, scheduler=None,
              num_total_steps=500000, rollout_length=2048,
              gamma=0.99, lam=0.95, eps_clip=0.2, K_epochs=4,
              batch_size=64, entropy_coef=0.01, device="cpu"):
    """
    주어진 환경과 모델로 PPO 알고리즘을 실행합니다.
    """
    print(f"--- {env.difficulty.upper()} 난이도 학습 시작 ---")

    all_rewards, recent_rewards = [], deque(maxlen=100)
    state = env.reset()
    episode_rewards = []

    for global_step in range(0, num_total_steps, rollout_length):
        log_states, log_actions, log_probs, log_values, log_rewards, log_masks = [], [], [], [], [], []

        for _ in range(rollout_length):
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_state, reward, done, info = env.step(action.item())
            episode_rewards.append(reward)

            log_states.append(state_t)
            log_actions.append(action)
            log_probs.append(dist.log_prob(action))
            log_values.append(value.item())
            log_rewards.append(reward)
            log_masks.append(1 - int(done))
            state = next_state

            if done:
                total_reward = sum(episode_rewards)
                all_rewards.append(total_reward)
                recent_rewards.append(total_reward)
                episode_rewards = []
                state = env.reset()

        # 주기적인 로그 출력
        if global_step % (rollout_length * 5) == 0:
            avg_reward = np.mean(recent_rewards) if recent_rewards else -1
            print(f"Step {global_step}/{num_total_steps} | 최근 100개 평균 보상: {avg_reward:.2f}")

        # GAE 및 Returns 계산
        with torch.no_grad():
            _, last_value_t = model(torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
            last_value = last_value_t.item()
        returns = compute_gae_and_returns(log_rewards, log_masks, log_values, last_value, gamma, lam)

        # 데이터 텐서 변환
        states_t = torch.cat(log_states)
        actions_t = torch.stack(log_actions)
        old_log_probs_t = torch.stack(log_probs).detach()
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        values_t = torch.tensor(log_values, dtype=torch.float32, device=device)
        advantages_t = (returns_t - values_t).detach()
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # K 에포크 동안 업데이트
        for _ in range(K_epochs):
            for i in range(0, rollout_length, batch_size):
                mb_indices = range(i, i + batch_size)
                mb_states = states_t[mb_indices]
                mb_actions = actions_t[mb_indices]
                mb_advantages = advantages_t[mb_indices]
                mb_returns = returns_t[mb_indices]
                mb_old_log_probs = old_log_probs_t[mb_indices]

                logits, values = model(mb_states)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                ratio = (new_log_probs - mb_old_log_probs).exp()
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * mb_advantages

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (mb_returns - values.squeeze()).pow(2).mean()

                loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if scheduler:
            scheduler.step()

    return model, all_rewards


# --- 3. 커리큘럼 학습 실행 함수 ---

def run_curriculum_learning():
    # --- 커리큘럼 및 하이퍼파라미터 정의 ---
    curriculum = ['easy', 'medium', 'hard']
    total_steps_per_stage = 500_000
    lr = 3e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    all_stage_rewards = {}  # 전체 학습 기록 저장

    # --- 각 단계를 순차적으로 학습 ---
    for i, difficulty in enumerate(curriculum):
        print(f"\n--- 💡 커리큘럼 단계 {i + 1}/{len(curriculum)}: '{difficulty}' 난이도 학습 시작 ---")

        # 1. 해당 난이도의 환경 생성
        env = GridEnv(difficulty=difficulty)

        # 2. 모델 준비
        if model is None:
            model = ActorCritic(env.observation_space.shape, env.action_space.n).to(device)
        else:
            print("이전 단계에서 학습된 모델 가중치를 불러옵니다...")
            model.load_state_dict(torch.load(f"model_{curriculum[i - 1]}.pth", map_location=device))

        # 3. 옵티마이저 및 스케줄러 생성
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.LambdaLR(optimizer,
                                                lr_lambda=lambda step: 1.0 - step / (total_steps_per_stage // 2048))

        # 4. PPO 학습 진행
        model, stage_rewards = train_ppo(
            env, model, optimizer, scheduler=scheduler,
            num_total_steps=total_steps_per_stage, device=device
        )

        all_stage_rewards[difficulty] = stage_rewards

        # 5. 현재 단계에서 학습된 모델 저장
        model_path = f"model_{difficulty}.pth"
        print(f"'{difficulty}' 난이도 학습 완료. 모델을 '{model_path}'에 저장합니다.")
        torch.save(model.state_dict(), model_path)

    print("\n--- ✅ 모든 커리큘럼 학습 완료! ---")
    return model, all_stage_rewards


# --- 4. 메인 실행 블록 ---

if __name__ == '__main__':
    final_model, all_rewards = run_curriculum_learning()

    print("\n--- 학습 종료, 그래프 생성 ---")

    file_path = './curriculum_results/'
    os.makedirs(file_path, exist_ok=True)

    plt.figure(figsize=(12, 7))
    for difficulty, rewards in all_rewards.items():
        # Pandas를 이용해 이동 평균을 계산하고 그래프 그리기
        smoothed_rewards = pd.Series(rewards).rolling(100, min_periods=1).mean()
        plt.plot(smoothed_rewards, label=f'Difficulty: {difficulty}')

    plt.title('PPO Training Rewards per Curriculum Stage (Smoothed)')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(file_path, 'Curriculum_Training_Rewards.png'))
    plt.show()