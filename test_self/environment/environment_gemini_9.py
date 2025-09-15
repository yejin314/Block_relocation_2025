import numpy as np
import gym
from gym import spaces
from collections import deque
import os


class GridEnv(gym.Env):
    """
    블록 퍼즐을 위한 Gym 환경.
    - 에이전트가 노란 블록은 한 칸씩, 회색 블록은 목표 좌표를 지정해 제어.
    """

    def __init__(self, grid_rows=5, grid_cols=6):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols

        # ✨ 1. 액션 스페이스 재설계
        # 노란 블록 이동(4) + 회색 블록 3개를 5x6=30개 위치로 보내는 명령(90)
        num_gray_blocks = 3
        num_grid_cells = self.grid_rows * self.grid_cols
        self.TOTAL_ACTIONS = 4 + (num_gray_blocks * num_grid_cells)

        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(self.TOTAL_ACTIONS)
        self.reset()

    def reset(self):
        self.yellow_block = {'row1': 0, 'col1': 0, 'row2': 1, 'col2': 0}
        self.gray_blocks = [
            {'row1': 0, 'col1': 4, 'row2': 1, 'col2': 4},
            {'row1': 1, 'col1': 2, 'row2': 1, 'col2': 2},
            {'row1': 3, 'col1': 0, 'row2': 3, 'col2': 2},
        ]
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

    # ✨ 2. step 함수 로직 전면 개편
    def step(self, action):
        if self.done:
            info = {'success': True}
            return self._get_obs(), 0.0, True, info

        info = {'success': False}
        self.current_step += 1
        reward = -0.01

        # --- 액션 해석 및 실행 ---
        if 0 <= action < 4:
            # === 저수준 제어: 노란색 블록 한 칸 이동 ===
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
            dr, dc = direction_map[action]
            nxt_pos = block_moved(self.yellow_block, dr, dc)

            collides = self._check_overlap(nxt_pos, self.gray_blocks) is not None
            if not self._is_in_bounds(nxt_pos) or collides:
                reward -= 0.1
            else:
                self.yellow_block = nxt_pos

        elif 4 <= action < self.TOTAL_ACTIONS:
            # === 고수준 제어: 회색 블록 목표 좌표로 이동 ===
            action_offset = action - 4
            num_cells = self.grid_rows * self.grid_cols

            target_idx = action_offset // num_cells
            dest_offset = action_offset % num_cells
            dest_r = dest_offset // self.grid_cols
            dest_c = dest_offset % self.grid_cols

            target_block = self.gray_blocks[target_idx]

            # 목표 블록이 없거나, 목표 지점이 유효하지 않으면 페널티
            if target_block is None:
                reward -= 0.2  # 존재하지 않는 블록 선택
            else:
                h = target_block['row2'] - target_block['row1'] + 1
                w = target_block['col2'] - target_block['col1'] + 1
                dest_pos = {'row1': dest_r, 'col1': dest_c, 'row2': dest_r + h - 1, 'col2': dest_c + w - 1}

                # 다른 블록 리스트 (장애물)
                obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]

                if not self._is_in_bounds(dest_pos) or self._check_overlap(dest_pos, obstacles) is not None:
                    reward -= 0.2  # 유효하지 않은 목표 지점 선택
                else:
                    # 경로 탐색
                    path_len = self._find_path(target_block, dest_pos, obstacles)
                    if path_len is not None:
                        self.gray_blocks[target_idx] = dest_pos
                        self.num_interactions += 1
                        reward -= path_len * 0.02  # 경로 길이에 비례한 비용
                    else:
                        reward -= 0.2  # 도달할 수 없는 목표 지점 선택

        # --- 종료 조건 확인 ---
        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True;
            reward += 10.0;
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True;
            reward -= 1.0

        info['block_pos'] = (self.yellow_block['row1'], self.yellow_block['col1'])
        return self._get_obs(), reward, self.done, info

    # ✨ 3. 경로 탐색을 위한 새로운 헬퍼 함수 추가
    def _find_path(self, start_block, dest_block, obstacles):
        """BFS를 사용해 시작 블록에서 목표 위치까지의 경로 길이를 찾습니다."""
        q = deque([(start_block, 0)])
        start_pos_tuple = (start_block['row1'], start_block['col1'])
        visited = {start_pos_tuple}

        while q:
            current_block, moves = q.popleft()

            if current_block['row1'] == dest_block['row1'] and current_block['col1'] == dest_block['col1']:
                return moves  # 경로 찾기 성공, 길이 반환

            if moves > 10: continue  # 너무 긴 경로는 탐색 중단

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_pos = block_moved(current_block, dr, dc)
                next_pos_tuple = (next_pos['row1'], next_pos['col1'])

                if next_pos_tuple in visited: continue
                if not self._is_in_bounds(next_pos) or self._check_overlap(next_pos, obstacles) is not None: continue

                visited.add(next_pos_tuple)
                q.append((next_pos, moves + 1))

        return None  # 경로 찾기 실패

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and
                0 <= block['col1'] <= block['col2'] < self.grid_cols)

    def _check_overlap(self, block, block_list):
        for idx, b in enumerate(block_list):
            if b and not (block['col2'] < b['col1'] or block['col1'] > b['col2'] or
                          block['row2'] < b['row1'] or block['row1'] > b['row2']):
                return idx
        return None

    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        for block in self.gray_blocks:
            if block: grid[block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear');
        for row in grid: print(' '.join(row))
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}