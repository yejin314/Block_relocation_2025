import numpy as np
import gym
from gym import spaces
from collections import deque
import os
import time


class GridEnv(gym.Env):
    """
    '현재 가상 영역' 및 '물리적 충돌'에서 복수의 블록을 탐지하고
    그에 따라 페널티를 조정하며, 상세한 충돌 로그를 반환하는 환경.
    """

    def __init__(self, grid_rows=5, grid_cols=6):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self.reset()

    def reset(self):
        self.yellow_block = {'row1': 1, 'col1': 2, 'row2': 2, 'col2': 2}
        self.gray_blocks = [
            {'row1': 0, 'col1': 0, 'row2': 0, 'col2': 2},
            {'row1': 0, 'col1': 4, 'row2': 0, 'col2': 4},
            {'row1': 1, 'col1': 0, 'row2': 3, 'col2': 1},
            {'row1': 3, 'col1': 2, 'row2': 3, 'col2': 3},
            {'row1': 2, 'col1': 4, 'row2': 4, 'col2': 4},
            {'row1': 4, 'col1': 2, 'row2': 4, 'col2': 2},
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

    def _resolve_multiple_collisions(self, colliding_indices, nxt_pos):
        """
        ✨ (수정됨)
        지정된 여러 블록을 재배치/제거하고 총 보상 페널티와 로그를 반환.
        'nxt_pos'를 기준으로 공간을 비우도록 명령.
        """
        total_penalty = 0
        collision_logs = []  # 로그를 담을 리스트 초기화

        colliding_block_locations = [self.gray_blocks[i] for i in colliding_indices]

        for i, target_idx in enumerate(colliding_indices):
            target_block = self.gray_blocks[target_idx]
            if not target_block: continue

            other_colliding_blocks = [b for j, b in enumerate(colliding_block_locations) if i != j]
            static_obstacles = [self.yellow_block] + \
                               [b for i, b in enumerate(self.gray_blocks) if i not in colliding_indices and b] + \
                               other_colliding_blocks

            # ✨ 비워야 할 공간을 'nxt_pos'로 정확하게 전달
            relocation_result = self._find_strategic_relocation(target_block, nxt_pos, static_obstacles)

            if relocation_result:
                new_pos, num_moves = relocation_result
                if num_moves <= 2:
                    self.gray_blocks[target_idx] = new_pos
                    self.num_interactions += 1
                    total_penalty -= 1.0
                    collision_logs.append(f"Block {target_idx} relocated to ({new_pos['row1']}, {new_pos['col1']}).")
                else:
                    self.gray_blocks[target_idx] = None
                    self.num_interactions += 2
                    total_penalty -= 2.0
                    collision_logs.append(f"Block {target_idx} removed (relocation cost: {num_moves} > 2).")
            else:
                self.gray_blocks[target_idx] = None
                self.num_interactions += 2
                total_penalty -= 2.0
                collision_logs.append(f"Block {target_idx} removed (no relocation path found).")

        return total_penalty, collision_logs

    def step(self, action):
        if self.done:
            info = {'success': True}
            return self._get_obs(), 0.0, True, info

        # ✨ info 딕셔너리에 'collision_details' 키를 미리 추가
        info = {'success': False, 'collision_details': []}
        self.current_step += 1
        reward = -0.001

        direction_map = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = direction_map[action]
        nxt_pos = block_moved(self.yellow_block, dr, dc)

        violating_indices = []
        current_virtual_area = self._get_virtual_area(self.yellow_block)
        for i, block in enumerate(self.gray_blocks):
            if block and self._is_overlap(block, current_virtual_area):
                if block['col1'] > self.yellow_block['col2'] and action == 3:
                    violating_indices.append(i)
                elif block['col2'] < self.yellow_block['col1'] and action == 2:
                    violating_indices.append(i)
                elif block['row1'] > self.yellow_block['row2'] and action == 1:
                    violating_indices.append(i)
                elif block['row2'] < self.yellow_block['row1'] and action == 0:
                    violating_indices.append(i)

        colliding_indices = self._check_all_overlaps(nxt_pos, self.gray_blocks)

        if not self._is_in_bounds(nxt_pos):
            reward -= 0.1
        elif colliding_indices:
            # ✨ nxt_pos를 인자로 전달하고, 로그를 함께 반환받음
            penalty, logs = self._resolve_multiple_collisions(colliding_indices, nxt_pos)
            reward += penalty
            info['collision_details'] = logs  # info 딕셔너리에 로그 저장
            self.yellow_block = nxt_pos
        elif violating_indices:
            reward -= 0.2 * len(violating_indices)
            self.yellow_block = nxt_pos
        else:
            self.yellow_block = nxt_pos

        if self.yellow_block['col2'] == self.grid_cols - 1:
            self.done = True
            reward += 0.0
            info['success'] = True
        elif self.current_step >= self.max_steps:
            self.done = True
            reward -= 1.0

        info['block_pos'] = (self.yellow_block['row1'], self.yellow_block['col1'])
        return self._get_obs(), reward, self.done, info

    def _get_virtual_area(self, block):
        return {'row1': max(0, block['row1'] - 1), 'col1': max(0, block['col1'] - 1),
                'row2': min(self.grid_rows - 1, block['row2'] + 1), 'col2': min(self.grid_cols - 1, block['col2'] + 1)}

    def _find_strategic_relocation(self, block_to_move, space_to_clear, static_obstacles):
        """ ✨ (수정됨) 제자리 재배치 오류를 해결하기 위해 후보 선정 로직 변경. """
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

            # ✨ 비워야 할 공간과 겹치지 않는 경우에만 후보로 인정
            if not self._is_overlap(current_block, space_to_clear):
                strategic_score = (self.grid_cols - 1 - current_block['col2']) + \
                                  min(current_block['row1'], self.grid_rows - 1 - current_block['row2'])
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
        return (0 <= block['row1'] <= block['row2'] < self.grid_rows and
                0 <= block['col1'] <= block['col2'] < self.grid_cols)

    def _check_all_overlaps(self, block, block_list):
        colliding_indices = []
        for idx, b in enumerate(block_list):
            if b and not (b['col2'] < block['col1'] or b['col1'] > block['col2'] or
                          b['row2'] < block['row1'] or b['row1'] > block['row2']):
                colliding_indices.append(idx)
        return colliding_indices

    def _is_overlap(self, a, b):
        return not (a['col2'] < b['col1'] or a['col1'] > b['col2'] or
                    a['row2'] < b['row1'] or a['row1'] > b['row2'])

    def render(self, mode='human'):
        grid = np.full((self.grid_rows, self.grid_cols), '⬜️')
        live_gray_blocks = [b for b in self.gray_blocks if b]
        for block in live_gray_blocks:
            grid[block['row1']:block['row2'] + 1, block['col1']:block['col2'] + 1] = '⬛️'
        y = self.yellow_block
        grid[y['row1']:y['row2'] + 1, y['col1']:y['col2'] + 1] = '🟨'
        os.system('cls' if os.name == 'nt' else 'clear')
        for row in grid: print(' '.join(row))
        print(f"Step: {self.current_step}/{self.max_steps} | Interactions: {self.num_interactions}")


def block_moved(block, dr, dc):
    return {'row1': block['row1'] + dr, 'col1': block['col1'] + dc,
            'row2': block['row2'] + dr, 'col2': block['col2'] + dc}


# -- 테스트용 실행 코드 --
if __name__ == '__main__':
    env = GridEnv()
    env.reset()

    for step in range(50):
        env.render()
        print(f"--- Step {step + 1} ---")

        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)

        # 충돌 로그가 있다면 출력
        if info.get('collision_details'):
            print(f"Collision Event: {info['collision_details']}")

        time.sleep(0.5)

        if done:
            print("\n★★★ 에피소드 종료 ★★★")
            env.render()
            break

    print("\n테스트 완료.")