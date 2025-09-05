# 파일 이름: main_hierarchical.py

import torch
import torch.optim as optim
import numpy as np
import time

from environment.environment_gemini_7 import GridEnv
from models import PathPlannerNet, PathExecutorNet


def get_intrinsic_reward(state, next_state, path_heatmap):
    """실행가가 경로를 잘 따라갔는지 평가하는 내재적 보상 함수 (예시)"""
    y_block = next_state[0]  # 노란 블록 채널

    # 노란 블록의 현재 위치 (row, col) 찾기
    pos = np.where(y_block == 1)
    if len(pos[0]) == 0: return 0.0

    # 해당 위치의 히트맵 값(매력도)을 내재적 보상으로 사용
    # 히트맵에서 더 높은 값을 가진 곳으로 이동했다면 높은 보상
    heatmap_value = path_heatmap[0, 0, pos[0][0], pos[1][0]].item()

    return heatmap_value * 0.1  # 스케일링


def run_hierarchical_example():
    env = GridEnv()

    planner = PathPlannerNet(env.observation_space.shape)
    executor = PathExecutorNet(env.observation_space.shape, env.action_space.n)

    # (실제 구현에서는 PPO에 맞는 옵티마이저와 업데이트 로직 필요)

    print("--- 계층적 RL 에이전트 예시 실행 ---")

    state = env.reset()
    done = False
    total_extrinsic_reward = 0

    for step in range(env.max_steps * 5):  # 전체 스텝
        if done:
            print(f"종료! 총 외부 보상: {total_extrinsic_reward:.2f}")
            state = env.reset()
            total_extrinsic_reward = 0

        # --- 1. 경로 계획 (매 10 스텝마다 새로운 계획 수립) ---
        if step % 10 == 0:
            print(f"\n--- Step {step}: 경로 계획가(Planner)가 새로운 경로 계획 수립 ---")
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                path_heatmap = planner(state_tensor)

        # --- 2. 경로 실행 ---
        # 실행가는 현재 상태와 경로 계획을 함께 입력받음
        state_with_path = torch.cat([torch.tensor(state, dtype=torch.float32).unsqueeze(0), path_heatmap], dim=1)

        # 경로를 따라가기 위한 저수준 행동 선택
        action = executor.select_action(state_with_path)

        # 환경에서 행동 실행
        next_state, extrinsic_reward, done, _ = env.step(action)

        # 내재적 보상 계산 (실행가 학습에 사용됨)
        intrinsic_reward = get_intrinsic_reward(state, next_state, path_heatmap)

        total_extrinsic_reward += extrinsic_reward

        print(f"Step {step}: 실행가(Executor) 행동: {action}, 외부 보상: {extrinsic_reward:.2f}, 내부 보상: {intrinsic_reward:.3f}")

        env.render()
        time.sleep(0.2)

        state = next_state

    env.close()


if __name__ == '__main__':
    run_hierarchical_example()