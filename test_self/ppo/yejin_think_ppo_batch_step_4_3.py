# 파일 이름: main.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import time
import numpy as np
from environment_gemini_5 import GridEnv
from collections import deque
import pandas as pd
import os


# ... (ActorCritic 클래스, compute_gae_and_returns 함수는 이전과 동일)
class ActorCritic(nn.Module):
    """PPO 에이전트를 위한 Actor-Critic 신경망 모델"""

    def __init__(self, input_shape, num_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU()
        )
        conv_out_size = 64 * input_shape[1] * input_shape[2]
        self.fc = nn.Sequential(nn.Linear(conv_out_size, 256), nn.ReLU())
        self.policy_head = nn.Linear(256, num_actions)
        self.value_head = nn.Linear(256, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


def compute_gae_and_returns(rewards, masks, values, last_value, gamma=0.99, lam=0.95):
    """GAE와 Returns를 계산합니다."""
    values = values + [last_value]
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * lam * masks[step] * gae
        returns.insert(0, gae + values[step])
    return returns


def train_ppo(env, model, optimizer, scheduler=None, num_total_steps=200000,
              rollout_length=512, gamma=0.99, lam=0.95,
              eps_clip=0.2, K_epochs=4, batch_size=64,
              entropy_coef=0.01, device="cpu"):
    """PPO 알고리즘으로 모델을 학습시킵니다."""
    print("--- 학습 시작 ---", flush=True)

    model.to(device)
    all_rewards, all_losses, all_relocations, all_success_rates = [], [], [], []
    recent_rewards, recent_successes = deque(maxlen=30), deque(maxlen=100)
    episode_rewards, episode_num, episode_len = [], 0, 0
    state = env.reset()

    for global_step in range(0, num_total_steps, rollout_length):
        # ... (로그 출력 및 롤아웃 데이터 수집은 이전과 동일)
        success_rate = (np.mean(recent_successes) * 100) if recent_successes else 0
        all_success_rates.append(success_rate)

        print(
            f"[진행] Step {global_step}/{num_total_steps} | "
            f"최근 평균 보상: {np.mean(recent_rewards):.3f} | "
            f"최근 성공률: {success_rate:.1f}% | "
            f"최신 Loss: {all_losses[-1] if all_losses else 'N/A'}",
            flush=True
        )

        log_states, log_actions, log_probs, log_values, log_rewards, log_masks, log_old_values = [], [], [], [], [], [], []

        for _ in range(rollout_length):
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_state, reward, done, info = env.step(action.item())
            episode_rewards.append(reward);
            episode_len += 1

            log_states.append(state_t);
            log_actions.append(action);
            log_probs.append(dist.log_prob(action))
            log_values.append(value.item());
            log_rewards.append(reward);
            log_masks.append(1 - int(done));
            log_old_values.append(value)
            state = next_state

            if done:
                total_reward = sum(episode_rewards)
                all_rewards.append(total_reward);
                recent_rewards.append(total_reward)
                all_relocations.append(env.num_interactions)
                recent_successes.append(1 if info.get('success', False) else 0)

                print(
                    f"[에피소드 종료] Ep {episode_num + 1} | "
                    f"보상: {total_reward:.3f} | 길이: {episode_len} | 재배치: {env.num_interactions}", flush=True
                )
                episode_rewards, episode_len = [], 0
                episode_num += 1
                state = env.reset()

        # ... (GAE 계산 및 데이터 텐서 변환은 이전과 동일)
        with torch.no_grad():
            _, last_value_tensor = model(torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
            last_value = last_value_tensor.item()

        returns = compute_gae_and_returns(log_rewards, log_masks, log_values, last_value, gamma, lam)
        states = torch.cat(log_states);
        actions = torch.stack(log_actions);
        old_log_probs = torch.stack(log_probs).detach()
        old_values = torch.cat(log_old_values).detach();
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        advantages = returns - old_values.squeeze(-1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        epoch_losses = []
        for _ in range(K_epochs):
            for mb_idx in torch.randperm(rollout_length).chunk(rollout_length // batch_size):
                logits, value = model(states[mb_idx])
                dist = Categorical(logits=logits)
                new_log_probs, entropy = dist.log_prob(actions[mb_idx]), dist.entropy().mean()

                ratio = (new_log_probs - old_log_probs[mb_idx]).exp()
                surr1 = ratio * advantages[mb_idx]
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantages[mb_idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (returns[mb_idx] - value.squeeze(-1)).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy

                epoch_losses.append(loss.item())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        # ✨ [추가] 스케줄러 업데이트
        if scheduler is not None:
            scheduler.step()

        all_losses.append(np.mean(epoch_losses))

    return model, all_rewards, all_losses, all_relocations, all_success_rates


if __name__ == '__main__':
    env = GridEnv()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- 환경 설정 ---\n사용 장치: {device}", flush=True)

    model = ActorCritic(env.observation_space.shape, env.action_space.n).to(device)

    # ✨ [변경] 하이퍼파라미터 변수화
    lr = 3e-4
    num_total_steps = 500000

    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ✨ [추가] 스케줄러 생성
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0 - step / (num_total_steps // 1024))

    model, all_rewards, all_losses, all_relocations, all_success_rates = train_ppo(
        env, model, optimizer, scheduler=scheduler, num_total_steps=num_total_steps,
        rollout_length=1024, batch_size=64, K_epochs=4, device=device, gamma=1.0
    )

    # ... (그래프 그리기 및 평가는 이전과 동일)
    file_path = './results/';
    os.makedirs(file_path, exist_ok=True)

    env_path = f'_{env.grid_rows}x{env.grid_cols}_재배치 불필요_3'

    df_result = pd.DataFrame(
        {'Episode': range(1, len(all_rewards) + 1), 'Reward': all_rewards, 'Relocations': all_relocations})
    result_file_path = 'Training result' + env_path + '.xlsx'
    df_result.to_excel(file_path + result_file_path, index=False)

    # --- 그래프 그리기 (3개의 그래프) ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    fig.tight_layout(pad=5.0)

    # 1. 보상 그래프
    axes[0].plot(pd.Series(all_rewards).rolling(20).mean(), label='Smoothed Reward')
    axes[0].set_title('PPO Training Rewards (Smoothed)');
    axes[0].set_xlabel('Episode');
    axes[0].set_ylabel('Total Reward');
    axes[0].grid(True)

    # 2. 성공률 그래프
    axes[1].plot(all_success_rates, color='tab:orange', label='Success Rate')
    axes[1].set_title('Episode Success Rate (%)');
    axes[1].set_xlabel('Rollout Step');
    axes[1].set_ylabel('Success Rate (%)');
    axes[1].grid(True)

    # 3. 재배치 횟수 그래프
    axes[2].plot(pd.Series(all_relocations).rolling(20).mean(), color='tab:green', label='Smoothed Relocations')
    axes[2].set_title('Number of Relocations per Episode (Smoothed)');
    axes[2].set_xlabel('Episode');
    axes[2].set_ylabel('Relocation Count');
    axes[2].grid(True)

    plt.savefig(os.path.join(file_path, 'PPO_Training_Metrics' + env_path + '.png'));
    plt.show()

    state = env.reset()
    for _ in range(100):
        env.render()
        time.sleep(0.2)
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            logits, _ = model(state_t)
            action = torch.argmax(logits, dim=-1)
        state, _, done, _ = env.step(action.item())
        if done: break
    print("Evaluation Finished.", flush=True)
    env.close()