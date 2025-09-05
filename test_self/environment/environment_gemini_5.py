# 파일 이름: environment.py

import numpy as np
import gym
from gym import spaces
from collections import deque
import os


class GridEnv(gym.Env):
    """
    블록 퍼즐을 위한 Gym 환경.
    - 상호작용 횟수에 따라 페널티가 증가하는 '동적 페널티' 시스템 적용.
    """

    def __init__(self, grid_rows=4, grid_cols=5):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(12)
        self.reset()

    def reset(self):
        # ... (이전과 동일)
        self.yellow_block = {'row1': 0, 'col1': 0, 'row2': 1, 'col2': 0}
        self.gray_blocks = [
            {'row1': 0, 'col1': 3, 'row2': 0, 'col2': 3},
            {'row1': 3, 'col1': 0, 'row2': 3, 'col2': 1},
            {'row1': 3, 'col1': 3, 'row2': 4, 'col2': 3},
            {'row1': 3, 'col1': 4, 'row2': 3, 'col2': 4},
        ]
        self.done = False
        self.num_interactions = 0
        self.max_steps = 150
        self.current_step = 0
        return self._get_obs()

    def _get_obs(self):
        # ... (이전과 동일)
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

        info = {'success': False}
        self.current_step += 1
        reward = -0.001

        # --- ✨ [핵심 변경] 동적 페널티 계산 로직 ---
        base_relocate_penalty = -1.0
        base_remove_penalty = -2.0
        # penalty_increase_factor = 0.5  # 상호작용 1회당 0.5씩 페널티 증가

        # 1. 이동 액션 (0-3)
        if 0 <= action <= 3:
            # ... (이전과 동일)
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
            dr, dc = direction_map[action]
            nxt_block = block_moved(self.yellow_block, dr, dc)

            if not self._is_in_bounds(nxt_block):
                reward -= 0.1
            elif self._check_overlap(nxt_block, self.gray_blocks) is not None:
                reward -= 0.1
            else:
                self.yellow_block = nxt_block

        # 2. 재배치 액션 (4-7)
        elif 4 <= action <= 7:
            direction_idx = action - 4
            target_idx, target_block = self._find_target_in_direction(direction_idx)

            if target_block:
                static_obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if
                                                          i != target_idx and b]
                relocation_result = self._find_strategic_relocation(target_block, target_block, static_obstacles)

                if relocation_result:
                    self.gray_blocks[target_idx] = relocation_result[0]
                    # ✨ 동적 페널티 적용
                    # dynamic_penalty = base_relocate_penalty - (self.num_interactions * penalty_increase_factor)
                    reward += base_relocate_penalty
                    self.num_interactions += 1
                else:
                    reward -= 0.2
            else:
                reward -= 0.2

        # 3. 제거 액션 (8-11)
        elif 8 <= action <= 11:
            direction_idx = action - 8
            target_idx, target_block = self._find_target_in_direction(direction_idx)

            if target_block:
                self.gray_blocks[target_idx] = None
                # ✨ 동적 페널티 적용
                # dynamic_penalty = base_remove_penalty - (self.num_interactions * penalty_increase_factor)
                reward += base_remove_penalty
                self.num_interactions += 2
            else:
                reward -= 0.2

        # 종료 조건 확인
        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True;
            reward += 0.0;
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True

        return self._get_obs(), reward, self.done, info

    # ... (render, _find_target_in_direction 등 나머지 모든 헬퍼 함수는 이전과 동일)
    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        for block in self.gray_blocks:
            if block:
                grid[block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear')
        for row in grid:
            print(' '.join(row))
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")

    def close(self):
        pass

    def _get_virtual_horizontal(self, block):
        return {'row1': max(0, block['row1'] - 1), 'col1': block['col1'],
                'row2': min(self.grid_rows - 1, block['row2'] + 1), 'col2': block['col2']}

    def _get_virtual_vertical(self, block):
        return {'row1': block['row1'], 'col1': max(0, block['col1'] - 1),
                'row2': block['row2'], 'col2': min(self.grid_cols - 1, block['col2'] + 1)}

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and
                0 <= block['col1'] <= block['col2'] < self.grid_cols)

    def _check_overlap(self, block, block_list):
        for idx, b in enumerate(block_list):
            if b and not (block['col2'] < b['col1'] or block['col1'] > b['col2'] or
                          block['row2'] < b['row1'] or block['row1'] > b['row2']):
                return idx
        return None

    def _is_overlap(self, a, b):
        return not (a['col2'] < b['col1'] or a['col1'] > b['col2'] or
                    a['row2'] < b['row1'] or a['row1'] > b['row2'])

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

    def _find_strategic_relocation(self, block_to_move, space_to_clear, static_obstacles):
        queue = deque([(block_to_move, 0)])
        visited = set([(block_to_move['row1'], block_to_move['col1'])])
        static_occupied = set()
        for obs in static_obstacles:
            for r in range(obs['row1'], obs['row2'] + 1):
                for c in range(obs['col1'], obs['col2'] + 1):
                    static_occupied.add((r, c))
        candidate_locations = []
        while queue:
            current_block, moves = queue.popleft()
            if not self._is_overlap(current_block, space_to_clear) or (
                    current_block['row1'] == space_to_clear['row1'] and current_block['col1'] == space_to_clear[
                'col1']):
                strategic_score = (self.grid_cols - 1 - current_block['col2']) + \
                                  min(current_block['row1'], self.grid_rows - 1 - current_block['row2'])
                final_score = moves - strategic_score * 0.5
                candidate_locations.append((final_score, current_block, moves))
            if moves > 5: continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_block_pos = {'row1': current_block['row1'] + dr, 'col1': current_block['col1'] + dc,
                                  'row2': current_block['row2'] + dr, 'col2': current_block['col2'] + dc}
                if (next_block_pos['row1'], next_block_pos['col1']) in visited: continue
                if not self._is_in_bounds(next_block_pos): continue
                next_occupied = set((r, c) for r in range(next_block_pos['row1'], next_block_pos['row2'] + 1)
                                    for c in range(next_block_pos['col1'], next_block_pos['col2'] + 1))
                if not next_occupied.isdisjoint(static_occupied): continue
                visited.add((next_block_pos['row1'], next_block_pos['col1']))
                queue.append((next_block_pos, moves + 1))
        if not candidate_locations: return None
        candidate_locations.sort(key=lambda x: x[0])
        best_candidate = candidate_locations[0]
        return best_candidate[1], best_candidate[2]


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}