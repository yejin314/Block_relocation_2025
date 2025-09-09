import numpy as np
import gym
from gym import spaces
from collections import deque
import os


class GridEnv(gym.Env):
    """
    블록 퍼즐을 위한 Gym 환경.
    - '주변 상호작용' 액션을 통해 가상 영역 내 블록과 상호작용.
    - 상호작용 성공 시에만 재배치/제거 횟수 카운트.
    """

    def __init__(self, grid_rows=5, grid_cols=6):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        # 액션 스페이스: 이동(4) + 주변 상호작용(1) = 5
        self.action_space = spaces.Discrete(5)
        self.reset()

    def reset(self):
        """환경을 초기 상태로 리셋합니다."""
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
        """현재 그리드 상태를 numpy 배열로 변환합니다."""
        obs = np.zeros((2, self.grid_rows, self.grid_cols), dtype=np.float32)
        y = self.yellow_block
        obs[0, y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = 1.0
        for block in self.gray_blocks:
            if block:
                obs[1, block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = 1.0
        return obs

    def step(self, action):
        """액션을 수행하고 다음 상태, 보상, 종료 여부를 반환합니다."""
        if self.done:
            # 에피소드가 종료된 경우, 현재 상태를 유지하며 즉시 반환
            info = {'success': True, 'block_pos': (self.yellow_block['row1'], self.yellow_block['col1'])}
            return self._get_obs(), 0.0, True, info

        info = {'success': False}
        self.current_step += 1
        reward = -0.001  # 시간 경과에 대한 작은 페널티

        # --- '주변 상호작용' 액션(4) 처리 ---
        if action == 4:
            target_idx, target_block = self._find_target_in_virtual_area()
            if target_block:
                static_obstacles = [self.yellow_block] + [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]
                relocation_result = self._find_strategic_relocation(target_block, target_block, static_obstacles)
                if relocation_result:
                    new_pos, num_moves = relocation_result
                    if num_moves <= 2:  # 재배치가 더 효율적
                        self.gray_blocks[target_idx] = new_pos
                        reward -= 1.0
                        self.num_interactions += 1
                    else:  # 제거가 더 효율적
                        self.gray_blocks[target_idx] = None
                        reward -= 2.0
                        self.num_interactions += 2
                else:  # 재배치 불가 시 필수적 제거
                    self.gray_blocks[target_idx] = None
                    reward -= 2.0
                    self.num_interactions += 2
            else:
                reward -= 0.2  # 상호작용 실패 페널티

        # --- '이동' 액션(0-3) 처리 ---
        else:
            direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # 상, 하, 좌, 우
            dr, dc = direction_map[action]
            nxt_block_pos = block_moved(self.yellow_block, dr, dc)

            if not self._is_in_bounds(nxt_block_pos):
                reward -= 0.1  # 벽 충돌
            elif self._check_overlap(nxt_block_pos, self.gray_blocks) is not None:
                reward -= 0.1  # 장애물 충돌
            else:
                self.yellow_block = nxt_block_pos  # 이동 성공

        # --- 종료 조건 확인 ---
        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True
            reward += 0.0  # 목표 달성 시 큰 보상
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True
            reward -= 1.0  # 타임아웃 페널티

        # ✨ [핵심 수정] main.py에서 경로를 추적할 수 있도록 블록의 현재 위치를 info에 추가
        info['block_pos'] = (self.yellow_block['row1'], self.yellow_block['col1'])

        return self._get_obs(), reward, self.done, info

    def _find_target_in_virtual_area(self):
        """가상 영역 내에 있는 첫 번째 방해 블록을 찾아 반환합니다."""
        vh = self._get_virtual_horizontal(self.yellow_block)
        vv = self._get_virtual_vertical(self.yellow_block)
        for idx, block in enumerate(self.gray_blocks):
            if block and (self._is_overlap(block, vh) or self._is_overlap(block, vv)):
                return idx, block
        return None, None

    def render(self, mode='human'):
        """그리드 환경을 콘솔에 렌더링합니다."""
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

    def _find_strategic_relocation(self, block_to_move, space_to_clear, static_obstacles):
        """최적의 재배치 위치를 탐색합니다 (BFS 기반)."""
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
                    current_block['row1'] == space_to_clear['row1'] and current_block['col1'] == space_to_clear['col1']):
                strategic_score = (self.grid_cols - 1 - current_block['col2']) + \
                                  min(current_block['row1'], self.grid_rows - 1 - current_block['row2'])
                final_score = moves - strategic_score * 0.5
                candidate_locations.append((final_score, current_block, moves))
            if moves > 5: continue
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_block_pos = block_moved(current_block, dr, dc)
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
    """블록의 좌표를 이동시킵니다."""
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}