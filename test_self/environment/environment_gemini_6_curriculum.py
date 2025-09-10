# 파일 이름: environment.py

import numpy as np
import gym
from gym import spaces
from collections import deque
import os
import random


class GridEnv(gym.Env):
    # ✨ [변경] custom_map 인자 추가
    def __init__(self, grid_rows=6, grid_cols=5, difficulty='hard', custom_map=None):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.difficulty = difficulty
        self.custom_map = custom_map # 사용자 정의 맵 저장
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(5)
        self.reset()

    def reset(self):
        # ✨ [변경] custom 난이도일 경우, 제공된 맵을 로드
        if self.difficulty == 'custom' and self.custom_map is not None:
            self.yellow_block = self.custom_map['yellow_block']
            # deepcopy를 사용하지 않으므로, 원본 맵이 바뀌지 않도록 복사
            self.gray_blocks = [block.copy() for block in self.custom_map['gray_blocks']]
        else:
            # 기존 커리큘럼 학습 시에는 무작위 맵 생성
            while True:
                if self._procedurally_generate_level():
                    if self._is_solvable():
                        break

        self.done = False
        self.num_interactions = 0
        self.max_steps = 150
        self.current_step = 0
        return self._get_obs()

    def _procedurally_generate_level(self):
        self.gray_blocks = []

        yellow_h, yellow_w = random.choice([(1, 1), (1, 2), (2, 1), (2, 2)])
        y_r = random.randint(0, self.grid_rows - yellow_h)
        y_c = random.randint(0, self.grid_cols - yellow_w)
        self.yellow_block = {'row1': y_r, 'col1': y_c, 'row2': y_r + yellow_h - 1, 'col2': y_c + yellow_w - 1}

        occupied_spaces = [self.yellow_block]

        if self.difficulty == 'easy':
            path_rows = set(range(self.yellow_block['row1'], self.yellow_block['row2'] + 1))
            for _ in range(random.randint(1, 2)):
                for _ in range(50):
                    g_h, g_w = random.choice([(1, 1), (1, 2), (2, 1)])

                    start_c = self.yellow_block['col2'] + 1
                    end_c = self.grid_cols - g_w
                    if start_c > end_c: continue  # ✨ [수정] 불가능한 경우 건너뛰기

                    r = random.randint(0, self.grid_rows - g_h)
                    c = random.randint(start_c, end_c)
                    new_block = {'row1': r, 'col1': c, 'row2': r + g_h - 1, 'col2': c + g_w - 1}

                    if not set(range(r, r + g_h)).intersection(path_rows) and not self._check_overlap(new_block,
                                                                                                      occupied_spaces):
                        self.gray_blocks.append(new_block);
                        occupied_spaces.append(new_block);
                        break
            return True  # 생성 성공

        elif self.difficulty == 'medium' or self.difficulty == 'hard':
            # ✨ [수정] 벽을 놓을 공간이 있는지 먼저 확인
            start_wall_col = self.yellow_block['col2'] + 2
            end_wall_col = self.grid_cols - 2  # 벽은 맨 끝 열에 놓일 수 없음
            if start_wall_col > end_wall_col:
                return False  # 불가능한配置이므로 재시도 요청

            wall_col = random.randint(start_wall_col, end_wall_col)
            path_rows = set(range(self.yellow_block['row1'], self.yellow_block['row2'] + 1))

            # --- Medium 난이도 ---
            if self.difficulty == 'medium':
                for r in range(self.grid_rows):
                    if r in path_rows: continue
                    wall_block = {'row1': r, 'col1': wall_col, 'row2': r, 'col2': wall_col}
                    self.gray_blocks.append(wall_block);
                    occupied_spaces.append(wall_block)

                blocker_h = len(path_rows);
                blocker_w = 1
                blocker_row = min(path_rows)
                blocker = {'row1': blocker_row, 'col1': wall_col, 'row2': blocker_row + blocker_h - 1,
                           'col2': wall_col + blocker_w - 1}
                self.gray_blocks.append(blocker)

            # --- Hard 난이도 ---
            else:
                for r in range(self.grid_rows):
                    if r in path_rows: continue
                    wall_block = {'row1': r, 'col1': wall_col, 'row2': r, 'col2': wall_col}
                    self.gray_blocks.append(wall_block);
                    occupied_spaces.append(wall_block)

                blocker_h = len(path_rows);
                blocker_w = 1
                blocker_row = min(path_rows)
                blocker = {'row1': blocker_row, 'col1': wall_col, 'row2': blocker_row + blocker_h - 1,
                           'col2': wall_col + blocker_w - 1}
                self.gray_blocks.append(blocker);
                occupied_spaces.append(blocker)

                side_blocker = {'row1': blocker_row, 'col1': wall_col - 1, 'row2': blocker_row + blocker_h - 1,
                                'col2': wall_col - 1}
                if self._is_in_bounds(side_blocker) and not self._check_overlap(side_blocker, occupied_spaces):
                    self.gray_blocks.append(side_blocker)

            return True  # 생성 성공

        return False  # 혹시 모를 예외 처리

    def _is_solvable(self):
        # ✨ [핵심 수정] 노란 블록의 실제 크기를 고려한 BFS 검증
        q = deque([(self.yellow_block['row1'], self.yellow_block['col1'])])
        visited = set([(self.yellow_block['row1'], self.yellow_block['col1'])])
        y_h = self.yellow_block['row2'] - self.yellow_block['row1'] + 1
        y_w = self.yellow_block['col2'] - self.yellow_block['col1'] + 1

        while q:
            r, c = q.popleft()
            if c + y_w - 1 >= self.grid_cols - 1: return True
            for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in visited: continue
                next_pos = {'row1': nr, 'col1': nc, 'row2': nr + y_h - 1, 'col2': nc + y_w - 1}
                if not self._is_in_bounds(next_pos): continue
                visited.add((nr, nc))
                q.append((nr, nc))
        return False

    def _get_obs(self):
        obs = np.zeros((2, self.grid_rows, self.grid_cols), dtype=np.float32)
        y = self.yellow_block
        obs[0, y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = 1.0
        for block in self.gray_blocks:
            if block: obs[1, block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = 1.0
        return obs

    def _get_virtual_horizontal(self, block):
        return {'row1': max(0, block['row1'] - 1), 'col1': block['col1'],
                'row2': min(self.grid_rows - 1, block['row2'] + 1), 'col2': block['col2']}

    def _get_virtual_vertical(self, block):
        return {'row1': block['row1'], 'col1': max(0, block['col1'] - 1), 'row2': block['row2'],
                'col2': min(self.grid_cols - 1, block['col2'] + 1)}

    def _find_target_in_virtual_area(self):
        vh = self._get_virtual_horizontal(self.yellow_block)
        vv = self._get_virtual_vertical(self.yellow_block)
        for idx, block in enumerate(self.gray_blocks):
            if block and (self._is_overlap(block, vh) or self._is_overlap(block, vv)): return idx, block
        return None, None

    def step(self, action):
        if self.done: return self._get_obs(), 0.0, True, {'success': True}

        info = {'success': False, 'interaction_type': 'none'}
        self.current_step += 1;
        reward = -0.01

        if action == 4:
            target_idx, target_block = self._find_target_in_virtual_area()
            if target_block:
                new_pos = self._find_strategic_relocation(target_idx, target_block)
                if new_pos:
                    self.gray_blocks[target_idx] = new_pos
                    info['interaction_type'] = 'relocated';
                    reward -= 1.0;
                    self.num_interactions += 1
                else:
                    self.gray_blocks[target_idx] = None
                    info['interaction_type'] = 'removed';
                    reward -= 2.0;
                    self.num_interactions += 1
            else:
                info['interaction_type'] = 'failed';
                reward -= 0.2
        else:
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
            dr, dc = direction_map[action]
            nxt_pos = block_moved(self.yellow_block, dr, dc)
            if not self._is_in_bounds(nxt_pos) or self._check_overlap(nxt_pos, self.gray_blocks):
                reward -= 0.1
            else:
                self.yellow_block = nxt_pos

        if self.yellow_block['col2'] >= self.grid_cols - 1:
            self.done = True;
            reward += 10.0;
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True
        return self._get_obs(), reward, self.done, info

    def _find_strategic_relocation(self, target_idx, block_to_move):
        static_obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]
        q = deque([(block_to_move, 0)]);
        visited = set([(block_to_move['row1'], block_to_move['col1'])])

        while q:
            current_block, moves = q.popleft()
            if moves > 0: return current_block  # 시작 위치 제외, 가장 가까운 유효 위치 반환
            if moves > 3: continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_pos = block_moved(current_block, dr, dc)
                if tuple(next_pos.values()) in visited: continue
                if not self._is_in_bounds(next_pos) or self._check_overlap(next_pos, static_obstacles): continue
                visited.add(tuple(next_pos.values()))
                q.append((next_pos, moves + 1))
        return None

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] < self.grid_rows and 0 <= block['col1'] < self.grid_cols and 0 <= block[
            'row2'] < self.grid_rows and 0 <= block['col2'] < self.grid_cols)

    def _is_overlap(self, a, b):
        return not (a['col2'] < b['col1'] or a['col1'] > b['col2'] or a['row2'] < b['row1'] or a['row1'] > b['row2'])

    def _check_overlap(self, block, block_list):
        for b in block_list:
            if b and self._is_overlap(block, b): return True
        return False

    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        for b in self.gray_blocks:
            if b: grid[b['row1']:b['row2'] + 1, b['col1']:b['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear')
        for row in grid: print(' '.join(row))
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")


def block_moved(block, dr, dc):
    y_h = block['row2'] - block['row1'] + 1
    y_w = block['col2'] - block['col1'] + 1
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc, 'row2': block['row1'] + dr + y_h - 1,
            'col2': block['col1'] + dc + y_w - 1}