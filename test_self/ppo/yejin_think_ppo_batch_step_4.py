# 파일 이름: main.py

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import time
import numpy as np
# ✨ 'environment.py'를 임포트하도록 수정
from test_self.environment.environment_gemini_8 import GridEnv
from collections import deque
import pandas as pd
import os


# === ActorCritic 모델 및 GAE 함수 (변경 없음) ===
class ActorCritic(nn.Module):
    """ ✨ [개선] 더 깊고 넓어진 Actor-Critic 신경망 모델 """

    def __init__(self, input_shape, num_actions):
        super().__init__()

        # [개선 1] CNN 레이어를 3개로 늘려 '더 넓은 시야' 확보
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 3, padding=1), nn.ReLU(),  # 필터 수 증가
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),  # 필터 수 증가
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU()  # 레이어 추가
        )

        # CNN 출력 크기를 동적으로 계산
        test_tensor = torch.zeros(1, *input_shape)
        with torch.no_grad():
            conv_out_size = self.conv(test_tensor).view(1, -1).size(1)

        # [개선 2] FC 레이어 뉴런 수를 늘려 '더 깊은 사고력' 확보
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),  # 뉴런 수 증가 (256 -> 512)
            nn.ReLU()
        )
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


def compute_gae_and_returns(rewards, masks, values, last_value, gamma=0.99, lam=0.95):
    values = values + [last_value]
    gae = 0;
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * lam * masks[step] * gae
        returns.insert(0, gae + values[step])
    return returns


# === PPO 학습 함수 (info 딕셔너리 사용하도록 수정) ===
def train_ppo_stable(env, model, optimizer, num_total_steps=50000,
                     rollout_length=256, gamma=0.99, lam=0.95,
                     eps_clip=0.2, K_epochs=4, batch_size=64,
                     value_clip_coef=0.5, entropy_coef=0.01, device="cpu"):
    print("--- 학습 시작 ---", flush=True)

    model.to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    all_rewards, all_losses, all_relocations, all_success_rates, all_steps = [], [], [], [], []

    recent_rewards = deque(maxlen=20)
    recent_successes = deque(maxlen=100)

    # ✨ [수정] episode_path 리스트 추가
    episode_rewards, episode_num, episode_len, episode_path = [], 0, 0, []
    state = env.reset()
    # ✨ [수정] 초기 위치를 경로에 추가 (환경에 따라 info['block_pos'] 대신 다른 키일 수 있음)
    # env.reset()이 info를 반환하지 않으므로, 초기 상태에서 위치를 직접 가져오는 로직이 필요할 수 있습니다.
    # 여기서는 첫 step 이후부터 경로를 기록하는 것으로 가정합니다.

    for global_step in range(0, num_total_steps, rollout_length):
        success_rate = (np.mean(recent_successes) * 100) if recent_successes else 0
        all_success_rates.append(success_rate)

        print(
            f"\n[진행] Step {global_step}/{num_total_steps} | "
            f"최근 평균 보상: {np.mean(recent_rewards):.3f} | "
            f"최근 성공률: {success_rate:.1f}% | "
            f"최신 Loss: {all_losses[-1] if all_losses else 'N/A'}",
            flush=True
        )
        states, actions, log_probs, values, rewards, masks, old_values = [], [], [], [], [], [], []

        for step in range(rollout_length):
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_state, reward, done, info = env.step(action.item())

            # ✨ [수정] info 딕셔너리에서 블록 위치를 가져와 경로에 추가
            # 'block_pos'는 예시이며, 실제 environment.py에 정의된 키를 사용해야 합니다.
            if 'block_pos' in info:
                episode_path.append(info['block_pos'])

            episode_rewards.append(reward)
            episode_len += 1
            states.append(state_t)
            actions.append(action)
            log_probs.append(dist.log_prob(action))
            values.append(value.item())
            rewards.append(reward)
            masks.append(1 - int(done))
            old_values.append(value)
            state = next_state

            if done:
                total_reward = sum(episode_rewards)
                all_rewards.append(total_reward)
                recent_rewards.append(total_reward)
                all_relocations.append(env.num_interactions)

                if info.get('success', False):
                    termination_log = "성공 (Success)"
                    recent_successes.append(1)
                else:
                    termination_log = "실패/타임아웃"
                    recent_successes.append(0)

                print(
                    f"[에피소드 종료] Ep {episode_num + 1} | 결과: {termination_log} | "
                    f"보상: {total_reward:.3f} | 길이: {episode_len} | 재배치: {env.num_interactions}", flush=True
                )
                # ✨ [수정] 저장된 이동 경로 출력
                print(f"  - 이동 경로: {episode_path}", flush=True)

                all_steps.append(episode_len)

                # ✨ [수정] 다음 에피소드를 위해 변수들 초기화
                episode_rewards, episode_len, episode_path = [], 0, []
                episode_num += 1
                state = env.reset()

        # ... (이하 코드는 동일) ...
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device == "cuda")):
            _, last_value_tensor = model(
                last_state_t := torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
            last_value = last_value_tensor.item()

        returns = compute_gae_and_returns(rewards, masks, values, last_value, gamma, lam)
        states, actions, old_log_probs = torch.cat(states), torch.stack(actions), torch.stack(log_probs).detach()
        old_values, returns = torch.cat(old_values).detach(), torch.tensor(returns, dtype=torch.float32, device=device)
        advantages = (returns - old_values.squeeze(-1));
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        rollout_losses = []
        for _ in range(K_epochs):
            for mb_idx in torch.randperm(rollout_length).chunk(rollout_length // batch_size):
                with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                    logits, value = model(states[mb_idx])
                    dist = Categorical(logits=logits)
                    new_log_probs, entropy = dist.log_prob(actions[mb_idx]), dist.entropy().mean()
                    ratio = (new_log_probs - old_log_probs[mb_idx]).exp()
                    surr1 = ratio * advantages[mb_idx];
                    surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantages[mb_idx]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value = value.squeeze(-1)
                    value_clipped = old_values[mb_idx].squeeze(-1) + torch.clamp(value - old_values[mb_idx].squeeze(-1),
                                                                                 -value_clip_coef, value_clip_coef)
                    loss_v_clipped = (value_clipped - returns[mb_idx]).pow(2);
                    loss_v_unclipped = (value - returns[mb_idx]).pow(2)
                    value_loss = 0.5 * torch.max(loss_v_clipped, loss_v_unclipped).mean()
                    loss = policy_loss + value_loss - entropy_coef * entropy
                rollout_losses.append(loss.item());
                optimizer.zero_grad()
                scaler.scale(loss).backward();
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(optimizer);
                scaler.update()
        all_losses.append(np.mean(rollout_losses))

    return model, all_rewards, all_steps, all_losses, all_relocations, all_success_rates


# === 실행 ===
if __name__ == '__main__':
    env = GridEnv(grid_rows=5, grid_cols=6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- 환경 설정 ---\n사용 장치: {device}", flush=True)

    model = ActorCritic(env.observation_space.shape, env.action_space.n).to(device)
    # ✨ [수정] PPO에서 일반적으로 사용되는 안정적인 학습률로 조정
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    model, all_rewards, all_steps, all_losses, all_relocations, all_success_rates = train_ppo_stable(
        env, model, optimizer, num_total_steps=200000, rollout_length=1024,
        batch_size=128, K_epochs=10, device=device, eps_clip=0.2, gamma=1.0, entropy_coef=0.001
    )

    file_path = './results/';
    os.makedirs(file_path, exist_ok=True)

    env_path = f'_{env.grid_rows}x{env.grid_cols}_재배치 필요_2_2ndcase'

    df_result = pd.DataFrame({'Episode': range(1, len(all_rewards) + 1), 'Steps': all_steps,'Reward': all_rewards, 'Relocations': all_relocations})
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

    # 2. 에피소드별 스텝 수 그래프 (이동 평균)
    axes[1].plot(pd.Series(all_steps).rolling(20).mean(), color='tab:orange',
                 label=f'Smoothed Steps')
    axes[1].set_title('Steps per Episode (Smoothed)');
    axes[1].set_xlabel('Episode');
    axes[1].set_ylabel('Steps');
    axes[1].grid(True)

    # 3. 재배치 횟수 그래프
    axes[2].plot(pd.Series(all_relocations).rolling(20).mean(), color='tab:green', label='Smoothed Relocations')
    axes[2].set_title('Number of Relocations per Episode (Smoothed)');
    axes[2].set_xlabel('Episode');
    axes[2].set_ylabel('Relocation Count');
    axes[2].grid(True)

    plt.savefig(os.path.join(file_path, 'PPO_Training_Metrics' + env_path + '.png'));
    plt.show()

    # === 평가 모드 ===
    state = env.reset()
    done = False
    for _ in range(100):  # 최대 100 스텝까지 평가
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