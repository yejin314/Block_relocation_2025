import numpy as np
import gym
from gym import spaces
from collections import deque
import os
import random


class GridEnv(gym.Env):
    """
    커리큘럼 학습을 위해 설계된 블록 퍼즐 환경.
    - 다양한 크기의 노란 블록을 지원.
    - 난이도별 절차적 맵 생성 기능 ('easy', 'medium', 'hard', 'custom')
    - 에이전트는 '재배치할 블록'을 선택, 환경은 BFS로 '최적 위치'를 계산.
    """
    # 생성 가능한 노란 블록의 크기 목록 정의
    YELLOW_BLOCK_SIZES = [(1, 1), (1, 2), (2, 1)]

    def __init__(self, grid_rows=5, grid_cols=6, difficulty='hard', custom_map=None, max_gray_blocks=5):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.difficulty = difficulty
        self.custom_map = custom_map
        self.max_gray_blocks = max_gray_blocks

        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)

        # 하이브리드 액션 스페이스 (노란 블록 이동 4 + 회색 블록 재배치 요청 max_gray_blocks)
        self.action_space = spaces.Discrete(4 + self.max_gray_blocks)
        self.reset()

    def reset(self):
        """환경을 리셋하고 난이도에 맞는 새 맵을 생성합니다."""
        if self.difficulty == 'custom' and self.custom_map is not None:
            # 사용자 정의 맵 로드
            self.yellow_block = self.custom_map['yellow_block'].copy()
            self.gray_blocks = [block.copy() for block in self.custom_map['gray_blocks']]
        else:
            # 난이도별 맵 절차적 생성
            while True:
                self._procedurally_generate_level()
                # 생성된 맵이 현재 난이도에 적합한지 검증
                if self._validate_level():
                    break

        # 생성된 회색 블록 수가 최대치보다 적으면 None으로 패딩
        while len(self.gray_blocks) < self.max_gray_blocks:
            self.gray_blocks.append(None)

        self.done = False
        self.num_interactions = 0
        self.max_steps = 150
        self.current_step = 0
        return self._get_obs()

    def _procedurally_generate_level(self):
        """난이도에 따라 블록들을 무작위로 배치합니다."""
        self.gray_blocks = []

        # 목록에서 노란 블록 크기를 무작위로 선택
        y_h, y_w = random.choice(self.YELLOW_BLOCK_SIZES)

        # 최소한의 이동 공간 확보
        if self.grid_cols - y_w - 1 <= 0:
            y_c = 0
        else:
            y_c = random.randint(0, self.grid_cols - y_w - 1)
        y_r = random.randint(0, self.grid_rows - y_h)

        self.yellow_block = {'row1': y_r, 'col1': y_c, 'row2': y_r + y_h - 1, 'col2': y_c + y_w - 1}

        occupied_spaces = [self.yellow_block]
        path_rows = set(range(self.yellow_block['row1'], self.yellow_block['row2'] + 1))

        if self.difficulty == 'easy':
            # Easy: 재배치 없이 길을 찾아갈 수 있도록 장애물 배치
            num_obstacles = random.randint(2, 4)
            for _ in range(num_obstacles):
                for _ in range(50):  # 50번 시도
                    g_r = random.randint(0, self.grid_rows - 1)
                    g_c = random.randint(0, self.grid_cols - 1)
                    new_block = {'row1': g_r, 'col1': g_c, 'row2': g_r, 'col2': g_c}
                    if self._check_overlap(new_block, occupied_spaces) is None:
                        occupied_spaces.append(new_block)
                        self.gray_blocks.append(new_block)
                        break

        elif self.difficulty == 'medium':
            # Medium: 하나의 블록을 반드시 옮겨야만 길이 생기도록 배치
            if self.yellow_block['col2'] + 1 >= self.grid_cols: return
            wall_c = self.yellow_block['col2'] + 1
            # 벽 생성
            for r in range(self.grid_rows):
                # 노란 블록의 이동 경로가 될 곳은 비워둠
                if r in path_rows: continue
                wall_block = {'row1': r, 'col1': wall_c, 'row2': r, 'col2': wall_c}
                occupied_spaces.append(wall_block)
                self.gray_blocks.append(wall_block)
            # 길을 막는 블록 생성 (노란 블록과 높이가 같음)
            blocker = {'row1': self.yellow_block['row1'], 'col1': wall_c,
                       'row2': self.yellow_block['row2'], 'col2': wall_c}
            occupied_spaces.append(blocker)
            self.gray_blocks.append(blocker)

        elif self.difficulty == 'hard':
            # Hard: 여러 블록이 얽혀있어 복잡한 재배치가 필요하도록 배치
            num_obstacles = random.randint(4, 6)
            for _ in range(num_obstacles):
                for _ in range(50):
                    # Hard에서는 더 큰 방해물도 생성
                    g_h, g_w = random.choice([(1, 1), (1, 2), (2, 1)])
                    if self.grid_rows - g_h < 0 or self.grid_cols - g_w < 0: continue
                    g_r = random.randint(0, self.grid_rows - g_h)
                    g_c = random.randint(0, self.grid_cols - g_w)
                    new_block = {'row1': g_r, 'col1': g_c, 'row2': g_r + g_h - 1, 'col2': g_c + g_w - 1}
                    if self._check_overlap(new_block, occupied_spaces) is None:
                        occupied_spaces.append(new_block)
                        self.gray_blocks.append(new_block)
                        break

    def _validate_level(self):
        """생성된 레벨이 각 난이도의 목표에 부합하는지 검증합니다."""
        if self.difficulty == 'easy':
            # Easy 레벨은 재배치 없이 클리어 가능해야 함
            return self._is_solvable(self.yellow_block, self.gray_blocks)
        elif self.difficulty == 'medium':
            # Medium 레벨은 재배치 없이는 클리어 불가능해야 함
            if self._is_solvable(self.yellow_block, self.gray_blocks):
                return False
            # 하지만 하나의 블록만 없애면 클리어 가능해야 함 (가장 마지막에 추가된 블록이 blocker)
            if self.gray_blocks and self._is_solvable(self.yellow_block, self.gray_blocks[:-1]):
                return True
            return False
        elif self.difficulty == 'hard':
            # Hard 레벨은 재배치 없이는 클리어 불가능해야 함
            return not self._is_solvable(self.yellow_block, self.gray_blocks)
        return True  # custom의 경우 항상 유효

    def _is_solvable(self, start_block, obstacles):
        """장애물을 고정된 벽으로 간주했을 때, 목표 지점까지 경로가 있는지 BFS로 확인합니다."""
        q = deque([(start_block, 0)])
        visited = {(start_block['row1'], start_block['col1'])}
        while q:
            current, _ = q.popleft()
            if current['col2'] == self.grid_cols - 1: return True
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = block_moved(current, dr, dc)
                if (nxt['row1'], nxt['col1']) in visited: continue
                if not self._is_in_bounds(nxt) or self._check_overlap(nxt, obstacles) is not None: continue
                visited.add((nxt['row1'], nxt['col1']))
                q.append((nxt, 0))
        return False

    def step(self, action):
        """에이전트의 행동을 받아 환경을 업데이트합니다."""
        if self.done: return self._get_obs(), 0.0, True, {'success': True}

        info = {'success': False}
        self.current_step += 1
        reward = -0.001

        if 0 <= action < 4:
            # 저수준 제어: 노란 블록 이동
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
            dr, dc = direction_map[action]
            nxt_pos = block_moved(self.yellow_block, dr, dc)
            if not self._is_in_bounds(nxt_pos) or self._check_overlap(nxt_pos, self.gray_blocks) is not None:
                reward -= 0.1
            else:
                self.yellow_block = nxt_pos

        elif 4 <= action < self.action_space.n:
            # 고수준 제어: 지정된 회색 블록 재배치 요청
            target_idx = action - 4

            if target_idx >= len(self.gray_blocks) or self.gray_blocks[target_idx] is None:
                reward -= 0.2  # 존재하지 않는 블록 선택
            else:
                target_block = self.gray_blocks[target_idx]
                obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]

                # 환경이 BFS로 최적의 재배치 위치를 계산
                relocation_result = self._find_strategic_relocation(target_block, obstacles)

                if relocation_result:
                    self.gray_blocks[target_idx] = relocation_result[0]  # [0]은 new_pos
                    self.num_interactions += 1
                    reward -= 0.5  # 재배치 비용
                else:
                    # 재배치할 공간이 없음 (매우 드문 경우)
                    reward -= 0.2

        # 종료 조건
        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True;
            reward += 0.0;
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True;
            reward -= 1.0

        info['block_pos'] = (self.yellow_block['row1'], self.yellow_block['col1'])
        return self._get_obs(), reward, self.done, info

    def _find_strategic_relocation(self, block_to_move, static_obstacles):
        """BFS를 사용해 가장 가깝고 전략적으로 유리한 재배치 위치를 계산합니다."""
        q = deque([(block_to_move, 0)])
        visited = {(block_to_move['row1'], block_to_move['col1'])}

        static_occupied = set()
        for obs in static_obstacles:
            for r in range(obs['row1'], obs['row2'] + 1):
                for c in range(obs['col1'], obs['col2'] + 1):
                    static_occupied.add((r, c))

        candidate_locations = []

        while q:
            current_block, moves = q.popleft()

            # 현재 위치를 벗어난 곳부터 후보지로 간주
            if moves > 0:
                is_overlapping_start = self._is_overlap(current_block, block_to_move)
                if not is_overlapping_start:
                    strategic_score = (self.grid_cols - 1 - current_block['col2']) + \
                                      min(current_block['row1'], self.grid_rows - 1 - current_block['row2'])
                    final_score = moves - strategic_score * 0.5  # 이동 거리는 짧고, 전략적 점수는 높은 곳
                    candidate_locations.append((final_score, current_block, moves))

            if moves > 5: continue  # 너무 먼 곳은 탐색하지 않음

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_pos = block_moved(current_block, dr, dc)
                if (next_pos['row1'], next_pos['col1']) in visited: continue
                if not self._is_in_bounds(next_pos): continue

                next_occupied = set((r, c) for r in range(next_pos['row1'], next_pos['row2'] + 1) for c in
                                    range(next_pos['col1'], next_pos['col2'] + 1))
                if not next_occupied.isdisjoint(static_occupied): continue

                visited.add((next_pos['row1'], next_pos['col1']))
                q.append((next_pos, moves + 1))

        if not candidate_locations: return None
        candidate_locations.sort(key=lambda x: x[0])
        return candidate_locations[0][1], candidate_locations[0][2]  # new_pos, num_moves

    def _get_obs(self):
        obs = np.zeros((2, self.grid_rows, self.grid_cols), dtype=np.float32)
        y = self.yellow_block
        obs[0, y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = 1.0
        for block in self.gray_blocks:
            if block:
                obs[1, block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = 1.0
        return obs

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and
                0 <= block['col1'] <= block['col2'] < self.grid_cols)

    def _check_overlap(self, block, block_list):
        for idx, b in enumerate(block_list):
            if b and not (b['col2'] < block['col1'] or b['col1'] > block['col2'] or
                          b['row2'] < block['row1'] or b['row1'] > block['row2']):
                return idx
        return None

    def _is_overlap(self, a, b):
        return not (a['col2'] < b['col1'] or a['col1'] > b['col2'] or a['row2'] < b['row1'] or a['row1'] > b['row2'])

    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        for block in self.gray_blocks:
            if block: grid[block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear');
        for row in grid: print(' '.join(row))
        print(
            f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions} | Difficulty: {self.difficulty}")


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}