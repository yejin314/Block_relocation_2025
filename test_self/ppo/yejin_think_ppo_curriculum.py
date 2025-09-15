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

from test_self.environment.environment_gemini_8_curriculum import GridEnv, block_moved


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.conv(x)
        out += residual # ✨ 핵심: 입력값을 다시 더해줌 (지름길)
        out = self.relu(out)
        return out


class ActorCritic(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(ActorCritic, self).__init__()
        self.conv_in = nn.Sequential(
            nn.Conv2d(input_shape[0], 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        # ✨ [변경] ResNet 블록 추가로 모델 깊이 증가
        self.residual_blocks = nn.Sequential(
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128)
        )
        with torch.no_grad():
            conv_out_size = self.residual_blocks(self.conv_in(torch.zeros(1, *input_shape))).view(1, -1).size(1)

        self.fc = nn.Sequential(nn.Linear(conv_out_size, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.residual_blocks(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)


def compute_gae(rewards, masks, values, last_value, gamma=0.99, lam=0.95):
    values = values + [last_value]
    gae = 0;
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
        gae = delta + gamma * lam * masks[step] * gae
        returns.insert(0, gae + values[step])
    return returns


def train_ppo(env, model, optimizer, num_total_steps=300000, rollout_length=2048,
              eps_clip=0.2, K_epochs=4, batch_size=64, entropy_coef=0.01, device="cpu"):
    print(f"--- {env.difficulty.upper()} 난이도 학습 시작 ---")

    # --- 로그 기록을 위한 변수들 ---
    all_rewards, all_interactions = [], []
    recent_rewards, recent_interactions = deque(maxlen=100), deque(maxlen=100)
    episode_count = 0

    # --- ✨ [핵심 수정] 올바른 학습 루프 구조 ---
    global_step = 0
    state = env.reset()
    episode_reward = 0

    while global_step < num_total_steps:
        # 1. 롤아웃(rollout) 데이터 수집
        log_states, log_actions, log_probs, log_values, log_rewards, log_masks = [], [], [], [], [], []

        for _ in range(rollout_length):
            global_step += 1  # 스텝 누적

            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(state_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

            next_state, reward, done, info = env.step(action.item())
            episode_reward += reward

            # 경험 저장
            log_states.append(state_t)
            log_actions.append(action)
            log_probs.append(dist.log_prob(action))
            log_values.append(value.item())
            log_rewards.append(reward)
            log_masks.append(1 - int(done))
            state = next_state

            if done:
                episode_count += 1
                total_interactions = env.num_interactions
                all_rewards.append(episode_reward)
                all_interactions.append(total_interactions)
                recent_rewards.append(episode_reward)
                recent_interactions.append(total_interactions)
                success_str = "성공" if info.get('success', False) else "실패"
                print(
                    f"에피소드: {episode_count} | 보상: {episode_reward:.3f} | 상호작용: {total_interactions} | 결과: {success_str}")

                state = env.reset()
                episode_reward = 0

        # 주기적인 평균 로그 출력
        if len(recent_rewards) > 0:
            avg_reward = np.mean(recent_rewards)
            avg_interactions = np.mean(recent_interactions)
            print(
                f"\n--- Step {global_step}/{num_total_steps} | 최근 100개 평균 보상: {avg_reward:.3f} | 평균 상호작용: {avg_interactions:.2f} ---\n")

        # 2. GAE 및 Returns 계산
        with torch.no_grad():
            _, last_value_t = model(torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
        returns = compute_gae(log_rewards, log_masks, log_values, last_value_t.item())

        # 3. 데이터 텐서 변환
        states_t = torch.cat(log_states)
        actions_t = torch.stack(log_actions).squeeze()
        old_log_probs_t = torch.stack(log_probs).squeeze().detach()
        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        values_t = torch.tensor(log_values, dtype=torch.float32, device=device)
        advantages_t = (returns_t - values_t).detach()
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # 4. K 에포크 동안 네트워크 업데이트
        for _ in range(K_epochs):
            # 롤아웃 데이터를 미니배치로 나누어 학습
            for i in range(0, rollout_length, batch_size):
                mb_indices = slice(i, i + batch_size)
                logits, values = model(states_t[mb_indices])
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_t[mb_indices])
                entropy = dist.entropy().mean()

                ratio = (new_log_probs - old_log_probs_t[mb_indices]).exp()
                surr1 = ratio * advantages_t[mb_indices]
                surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantages_t[mb_indices]

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (returns_t[mb_indices] - values.squeeze()).pow(2).mean()

                loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

    return model, all_rewards, all_interactions


def run_curriculum_learning():
    curriculum_steps = {
        'easy': 150_000,
        'medium': 400_000,
        'hard': 800_000,
    }

    # ✨ [핵심 변경] 난이도별 하이퍼파라미터 딕셔너리 정의
    curriculum_hyperparams = {
        'easy': {
            'lr': 5e-4,  # 쉬운 단계: 빠르게 학습하기 위해 학습률 약간 높임
            'entropy_coef': 0.01,  # 쉬운 단계: 탐험보다 수렴에 집중
            'K_epochs': 4,  # 쉬운 단계: 데이터 재활용 횟수 줄여 과적합 방지
            'batch_size': 64,  # 쉬운 단계: 미니배치 크기 줄여 업데이트 빈도 높임
        },
        'medium': {
            'lr': 3e-4,  # 중간 단계: 표준 학습률
            'entropy_coef': 0.015,  # 중간 단계: 적절한 탐험 유지
            'K_epochs': 8,
            'batch_size': 128,
        },
        'hard': {
            'lr': 1e-4,  # 어려운 단계: 안정적인 미세 조정을 위해 학습률 낮춤
            'entropy_coef': 0.025,  # 어려운 단계: 복잡한 문제 해결을 위한 적극적인 탐험 유도
            'K_epochs': 10,
            'batch_size': 128,
        }
    }

    curriculum_order = ['easy', 'medium', 'hard']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    all_stage_rewards, all_stage_interactions = {}, {}

    for i, difficulty in enumerate(curriculum_order):
        print(f"\n--- 💡 커리큘럼 단계 {i + 1}/{len(curriculum_order)}: '{difficulty}' 난이도 학습 시작 ---")

        env = GridEnv(difficulty=difficulty)

        if model is None:
            model = ActorCritic(env.observation_space.shape, env.action_space.n).to(device)
        else:
            model_path_to_load = f"model_{curriculum_order[i - 1]}.pth"
            if os.path.exists(model_path_to_load):
                print(f"'{model_path_to_load}' 에서 학습된 모델 가중치를 불러옵니다...")
                model.load_state_dict(torch.load(model_path_to_load, map_location=device))
            else:
                print(f"경고: '{model_path_to_load}' 파일을 찾을 수 없습니다. 이전 단계 학습을 건너뜁니다.")

        # ✨ [핵심 변경] 현재 난이도에 맞는 하이퍼파라미터를 가져옴
        current_hyperparams = curriculum_hyperparams[difficulty]

        optimizer = optim.Adam(model.parameters(), lr=current_hyperparams['lr'])  # ✨ [변경]

        model, stage_rewards, stage_interactions = train_ppo(
            env, model, optimizer,
            num_total_steps=curriculum_steps[difficulty],
            device=device,
            # ✨ [핵심 변경] 난이도별 하이퍼파라미터 전달
            K_epochs=current_hyperparams['K_epochs'],
            batch_size=current_hyperparams['batch_size'],
            entropy_coef=current_hyperparams['entropy_coef'],
            # gamma, lam, eps_clip은 모든 난이도에서 동일하게 적용하거나, 필요 시 추가할 수 있습니다.
            # 현재 train_ppo의 기본값을 사용하도록 둡니다.
        )

        all_stage_rewards[difficulty] = stage_rewards
        all_stage_interactions[difficulty] = stage_interactions

        model_path = f"model_{difficulty}.pth"
        print(f"'{difficulty}' 난이도 학습 완료. 모델을 '{model_path}'에 저장합니다.")
        torch.save(model.state_dict(), model_path)

    print("\n--- ✅ 모든 커리큘럼 학습 완료! ---")
    return model, all_stage_rewards, all_stage_interactions


def evaluate_agent(model_path, custom_map=None, num_episodes=50, device="cpu"):
    """
    학습된 최종 모델의 성능을 평가하고, 평가 기록을 반환합니다.
    """
    difficulty = 'custom' if custom_map else 'hard'
    print(f"\n--- 최종 평가 시작 (모델: {model_path}, 난이도: {difficulty}) ---")

    eval_env = GridEnv(grid_rows=5, grid_cols=6, difficulty=difficulty, custom_map=custom_map)
    model = ActorCritic(eval_env.observation_space.shape, eval_env.action_space.n).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 평가 기록을 위한 리스트
    all_rewards, all_interactions, all_steps, all_success = [], [], [], []

    for i in range(num_episodes):
        state, done, total_reward = eval_env.reset(), False, 0
        while not done:
            with torch.no_grad():
                logits, _ = model(torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
                action = torch.argmax(logits, dim=1).item()
            state, reward, done, info = eval_env.step(action)
            total_reward += reward

        success = 1 if info.get('success', False) else 0
        print(
            f"평가 에피소드 {i + 1}/{num_episodes} | 결과: {'성공' if success else '실패'} | 최종 보상: {total_reward:.2f} | 상호작용: {eval_env.num_interactions}")

        all_rewards.append(total_reward)
        all_interactions.append(eval_env.num_interactions)
        all_steps.append(eval_env.current_step)
        all_success.append(success)

    # 최종 요약 결과 출력
    print("\n--- 최종 평가 요약 ---")
    print(f"성공률: {np.mean(all_success) * 100:.2f}%")
    print(f"평균 보상: {np.mean(all_rewards):.2f}")
    # ... (다른 요약 출력)

    # ✨ [핵심 변경] 평가 기록을 담은 딕셔너리 반환
    return {
        "rewards": all_rewards,
        "interactions": all_interactions,
        "steps": all_steps,
        "success_rate": np.mean(all_success)
    }


if __name__ == '__main__':
    final_model, all_rewards, all_interactions = run_curriculum_learning()

    file_path = './curriculum_results/'
    os.makedirs(file_path, exist_ok=True)

    env_path = '_5x6_재배치 필요_2'

    fig, axes = plt.subplots(2, 1, figsize=(12, 12));
    fig.tight_layout(pad=5.0)
    for d, r in all_rewards.items(): axes[0].plot(pd.Series(r).rolling(100, 1).mean(), label=f'Difficulty: {d}')
    axes[0].set_title('Rewards per Stage (Smoothed)');
    axes[0].set_xlabel('Episode');
    axes[0].set_ylabel('Total Reward');
    axes[0].grid(True);
    axes[0].legend()
    for d, i in all_interactions.items(): axes[1].plot(pd.Series(i).rolling(100, 1).mean(), label=f'Difficulty: {d}')
    axes[1].set_title('Interactions per Episode (Smoothed)');
    axes[1].set_xlabel('Episode');
    axes[1].set_ylabel('Interaction Count');
    axes[1].grid(True);
    axes[1].legend()
    plt.savefig(os.path.join(file_path, 'Curriculum_Training_Metrics' + env_path + '.png'));
    plt.show()

    results_data = []
    for d in all_rewards.keys():
        for i in range(len(all_rewards[d])):
            results_data.append({'Difficulty': d, 'Episode': i + 1, 'Reward': all_rewards[d][i],
                                 'Interactions': all_interactions[d][i]})
    df = pd.DataFrame(results_data)
    excel_filename = os.path.join(file_path, 'training_results' + env_path + '.xlsx')
    df.to_excel(excel_filename, index=False)
    print(f"결과가 '{excel_filename}' 파일에 저장되었습니다.")

    # 3. 최종 평가 실행
    final_model_path = "model_hard.pth"
    if os.path.exists(final_model_path):
        my_test_map = {
            'yellow_block': {'row1': 0, 'col1': 0, 'row2': 1, 'col2': 0},
            'gray_blocks': [
                {'row1': 0, 'col1': 4, 'row2': 1, 'col2': 4},
                {'row1': 1, 'col1': 2, 'row2': 1, 'col2': 2},
                {'row1': 3, 'col1': 0, 'row2': 3, 'col2': 2},

            ]
        }
        # ✨ [핵심 변경] 평가 결과를 변수에 저장
        evaluation_results = evaluate_agent(final_model_path, custom_map=my_test_map, num_episodes=1000)

        # 4. ✨ [핵심 추가] 평가 결과를 그래프와 Excel 파일로 저장
        print("\n--- 평가 결과 저장 중 ---")

        # 4-1. 평가 결과 그래프 생성
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Final Evaluation Results')

        axes[0].plot(evaluation_results['rewards'], marker='o', linestyle='-')
        axes[0].set_title('Rewards per Evaluation Episode')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Total Reward')
        axes[0].grid(True)

        axes[1].plot(evaluation_results['interactions'], marker='x', linestyle='--', color='orange')
        axes[1].set_title('Interactions per Evaluation Episode')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Interaction Count')
        axes[1].grid(True)

        plt.savefig(os.path.join(file_path, 'Evaluation_Metrics.png'))
        plt.show()

        # 4-2. 평가 결과 Excel 파일 생성
        df_eval = pd.DataFrame({
            'Episode': range(1, len(evaluation_results['rewards']) + 1),
            'Reward': evaluation_results['rewards'],
            'Interactions': evaluation_results['interactions'],
            'Steps': evaluation_results['steps'],
            'Success': [bool(s) for s in evaluation_results['success_rate']]  # 0/1을 True/False로
        })

        eval_excel_path = os.path.join(file_path, 'evaluation_results' + env_path + '.xlsx')
        df_eval.to_excel(eval_excel_path, index=False)
        print(f"✅ 평가 결과가 '{eval_excel_path}' 파일에 성공적으로 저장되었습니다.")