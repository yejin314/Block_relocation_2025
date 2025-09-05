# 파일 이름: models.py

import torch
import torch.nn as nn
from torch.distributions import Categorical


# 네트워크 1: 경로 계획가 (Path Planner)
class PathPlannerNet(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU())
        self.path_head = nn.Conv2d(128, 1, 1)

    def forward(self, state):
        x = self.conv(state)
        path_heatmap = self.path_head(x)
        return path_heatmap


# 네트워크 2: 경로 실행가 (Path Executor)
class PathExecutorNet(nn.Module):
    def __init__(self, input_shape, num_actions):
        super().__init__()
        # 입력: 그리드 상태(2) + 경로 히트맵(1) = 3채널
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0] + 1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())

        test_tensor = torch.zeros(1, input_shape[0] + 1, input_shape[1], input_shape[2])
        with torch.no_grad():
            conv_out_size = self.conv(test_tensor).view(1, -1).size(1)

        self.fc = nn.Sequential(nn.Linear(conv_out_size, 512), nn.ReLU())
        self.policy_head = nn.Linear(512, num_actions)
        self.value_head = nn.Linear(512, 1)

    def forward(self, state_with_path):
        x = self.conv(state_with_path)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)

    def select_action(self, state_with_path):
        """주어진 상태와 경로에서 행동을 선택 (실제 학습에서는 PPO 로직 필요)"""
        logits, _ = self.forward(state_with_path)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item()