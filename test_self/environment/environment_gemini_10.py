import numpy as np
import gym
from gym import spaces
from collections import deque
import os


class GridEnv(gym.Env):
    """
    '현재 가상 영역' 마스킹과 '자동 재배치' 기능이 결합된 환경.
    """

    def __init__(self, grid_rows=5, grid_cols=6):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        # Action: 0:상, 1:하, 2:좌, 3:우 (재배치는 자동이므로 4가지)
        self.action_space = spaces.Discrete(4)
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

    def _handle_relocation(self, target_idx, target_block):
        """(내부용) 지정된 블록을 재배치/제거하고 보상 페널티 반환."""
        static_obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]
        relocation_result = self._find_strategic_relocation(target_block, target_block, static_obstacles)

        if relocation_result:
            new_pos, num_moves = relocation_result
            if num_moves <= 2:
                self.gray_blocks[target_idx] = new_pos;
                self.num_interactions += 1;
                return -1.0
            else:
                self.gray_blocks[target_idx] = None;
                self.num_interactions += 2;
                return -2.0
        else:
            self.gray_blocks[target_idx] = None;
            self.num_interactions += 2;
            return -2.0

    def step(self, action):
        if self.done:
            info = {'success': True};
            return self._get_obs(), 0.0, True, info

        info = {'success': False}
        self.current_step += 1
        reward = -0.001

        direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = direction_map[action]
        nxt_pos = block_moved(self.yellow_block, dr, dc)

        # ✨ 1. 액션 마스킹 규칙: '현재 가상 영역'을 침범하는가?
        is_violating_personal_space = False
        current_virtual_area = self._get_virtual_area(self.yellow_block)
        for block in self.gray_blocks:
            if block and self._is_overlap(block, current_virtual_area):
                # 블록의 상대 위치에 따라 해당 방향 이동을 '나쁜 수'로 간주
                if block['col1'] > self.yellow_block['col2'] and action == 3: is_violating_personal_space = True; break
                if block['col2'] < self.yellow_block['col1'] and action == 2: is_violating_personal_space = True; break
                if block['row1'] > self.yellow_block['row2'] and action == 1: is_violating_personal_space = True; break
                if block['row2'] < self.yellow_block['row1'] and action == 0: is_violating_personal_space = True; break

        # ✨ 2. 물리적 충돌 규칙: '다음 위치'가 막혔는가?
        colliding_idx = self._check_overlap(nxt_pos, self.gray_blocks)

        # ✨ 3. 규칙에 따라 행동 처리
        if not self._is_in_bounds(nxt_pos):
            # 경우 A: 맵 밖으로 이동 시도
            reward -= 0.1
        elif colliding_idx is not None:
            # 경우 B: 물리적 충돌 발생 시 -> 재배치/제거 시도
            target_block = self.gray_blocks[colliding_idx]
            reward += self._handle_relocation(colliding_idx, target_block)
            self.yellow_block = nxt_pos  # 재배치 후 이동 성공
        elif is_violating_personal_space:
            # 경우 C: 물리적 충돌은 없으나, 가상 영역 규칙 위반 시 -> 페널티
            reward -= 0.2  # 불필요하게 접근한 것에 대한 페널티
            self.yellow_block = nxt_pos  # 이동은 허용
        else:
            # 경우 D: 아무 문제 없는 안전한 이동
            self.yellow_block = nxt_pos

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

    # (이하 헬퍼 함수들은 이전과 동일합니다)
    def _get_virtual_area(self, block):
        return {'row1': max(0, block['row1'] - 1), 'col1': max(0, block['col1'] - 1),
                'row2': min(self.grid_rows - 1, block['row2'] + 1), 'col2': min(self.grid_cols - 1, block['col2'] + 1)}

    def _find_strategic_relocation(self, block_to_move, space_to_clear, static_obstacles):
        q = deque([(block_to_move, 0)])
        visited = set([(block_to_move['row1'], block_to_move['col1'])])
        static_occupied = set()
        for obs in static_obstacles:
            for r in range(obs['row1'], obs['row2'] + 1):
                for c in range(obs['col1'], obs['col2'] + 1):
                    static_occupied.add((r, c))
        candidate_locations = []
        while q:
            current_block, moves = q.popleft()
            if not self._is_overlap(current_block, space_to_clear) or (
                    current_block['row1'] == space_to_clear['row1'] and current_block['col1'] == space_to_clear[
                'col1']):
                strategic_score = (self.grid_cols - 1 - current_block['col2']) + min(current_block['row1'],
                                                                                     self.grid_rows - 1 - current_block[
                                                                                         'row2'])
                final_score = moves - strategic_score * 0.5
                candidate_locations.append((final_score, current_block, moves))
            if moves > 5: continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_block_pos = block_moved(current_block, dr, dc)
                if (next_block_pos['row1'], next_block_pos['col1']) in visited: continue
                if not self._is_in_bounds(next_block_pos): continue
                next_occupied = set((r, c) for r in range(next_block_pos['row1'], next_block_pos['row2'] + 1) for c in
                                    range(next_block_pos['col1'], next_block_pos['col2'] + 1))
                if not next_occupied.isdisjoint(static_occupied): continue
                visited.add((next_block_pos['row1'], next_block_pos['col1']))
                q.append((next_block_pos, moves + 1))
        if not candidate_locations: return None
        candidate_locations.sort(key=lambda x: x[0])
        return candidate_locations[0][1], candidate_locations[0][2]

    def _is_in_bounds(self, block):
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and 0 <= block['col1'] <= block[
            'col2'] < self.grid_cols)

    def _check_overlap(self, block, block_list):
        for idx, b in enumerate(block_list):
            if b and not (
                    b['col2'] < block['col1'] or b['col1'] > block['col2'] or b['row2'] < block['row1'] or b['row1'] >
                    block['row2']):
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
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}