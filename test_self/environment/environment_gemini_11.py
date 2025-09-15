import numpy as np
import gym
from gym import spaces
from collections import deque
import os


class GridEnv(gym.Env):
    """
    가상 영역 침범 시 페널티를 부여하고,
    물리적 충돌 시에는 자동 재배치를 수행하는 환경.
    """

    def __init__(self, grid_rows=5, grid_cols=6):
        super(GridEnv, self).__init__()
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(2, self.grid_rows, self.grid_cols),
                                            dtype=np.float32)
        # Action: 0:상, 1:하, 2:좌, 3:우
        self.action_space = spaces.Discrete(4)
        self.reset()

    def reset(self):
        self.yellow_block = {'row1': 1, 'col1': 1, 'row2': 2, 'col2': 1}
        self.gray_blocks = [
            {'row1': 0, 'col1': 3, 'row2': 1, 'col2': 4},
            {'row1': 3, 'col1': 3, 'row2': 3, 'col2': 4},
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

    # GridEnv 클래스 내에 추가/수정될 함수들

    def _handle_relocation(self, target_idx, target_block):
        """
        노란 블록의 미래 경로를 예측하고, 그 경로를 방해하지 않는 위치로만
        재배치 또는 제거를 실행하는 메인 함수.
        """
        # --- 1단계: 노란 블록의 최적 경로 예측 ---
        # 재배치할 블록이 잠시 없다고 가정한 상태의 장애물 목록
        temp_obstacles = [b for i, b in enumerate(self.gray_blocks) if i != target_idx and b]

        # 노란 블록의 현재 위치에서 목적지까지의 최적 경로 좌표들을 계산
        path_to_avoid_coords = self._find_optimal_path_for_yellow(self.yellow_block, temp_obstacles)

        if path_to_avoid_coords is None:
            # 만약 노란 블록의 경로 자체가 없다면 (매우 드문 경우),
            # 안전지대 탐색 없이 가장 가까운 곳으로 재배치를 시도 (단순 모드)
            path_to_avoid_coords = set()

        # --- 2단계: '안전지대' 탐색 ---
        # 현재 노란 블록 위치와 다른 회색 블록들을 기본 장애물로 설정
        static_obstacles = [self.yellow_block] + temp_obstacles

        # 예측된 경로를 피해 이동할 '안전지대' 탐색
        safe_spot_result = self._find_safe_relocation_spot(target_block, static_obstacles, path_to_avoid_coords)

        # --- 3단계: 최종 결정 ---
        if safe_spot_result:
            # '안전지대'를 찾았으면 해당 위치로 재배치
            new_pos, num_moves = safe_spot_result
            self.gray_blocks[target_idx] = new_pos
            self.num_interactions += 1
            return -1.0  # 재배치 비용
        else:
            # '안전지대'를 찾지 못했으면 블록 제거
            self.gray_blocks[target_idx] = None
            self.num_interactions += 2
            return -2.0  # 제거 비용

    def _find_optimal_path_for_yellow(self, start_block, obstacles):
        """
        (헬퍼 1) BFS를 사용해 노란 블록의 최단 경로를 찾아,
        경로를 구성하는 모든 좌표의 집합(set)을 반환합니다.
        """
        q = deque([start_block])
        # visited 딕셔너리는 (좌표 튜플): 부모 블록 딕셔너리 형태로 경로를 추적
        visited = {(start_block['row1'], start_block['col1']): None}
        goal_pos = None

        while q:
            current = q.popleft()
            # 오른쪽 끝에 도달하면 성공
            if current['col2'] == self.grid_cols - 1:
                goal_pos = current
                break

            # 오른쪽을 우선적으로 탐색하여 직선 경로를 선호하도록 만듦
            for dr, dc in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
                nxt = block_moved(current, dr, dc)
                if (nxt['row1'], nxt['col1']) in visited: continue
                if not self._is_in_bounds(nxt) or self._check_overlap(nxt, obstacles) is not None: continue

                visited[(nxt['row1'], nxt['col1'])] = current
                q.append(nxt)

        if goal_pos is None:
            return None  # 경로를 찾지 못함

        # --- 경로 역추적 및 좌표 변환 ---
        path_coords = set()
        curr_step_block = goal_pos
        while curr_step_block is not None:
            # 블록이 차지하는 모든 셀의 좌표를 path_coords에 추가
            for r in range(curr_step_block['row1'], curr_step_block['row2'] + 1):
                for c in range(curr_step_block['col1'], curr_step_block['col2'] + 1):
                    path_coords.add((r, c))
            # 부모 블록을 찾아 한 단계 뒤로 이동
            curr_step_block = visited.get((curr_step_block['row1'], curr_step_block['col1']))

        return path_coords

    def _find_safe_relocation_spot(self, block_to_move, static_obstacles, path_to_avoid_coords):
        """
        (헬퍼 2) BFS를 사용해 'path_to_avoid_coords'를 피해
        움직일 수 있는 가장 가까운 '안전지대'를 찾습니다.
        """
        q = deque([(block_to_move, 0)])
        visited = {(block_to_move['row1'], block_to_move['col1'])}

        # 실제 장애물(다른 블록)과 가상 장애물(예측 경로)을 모두 합쳐서 금지 구역 설정
        static_occupied_coords = set()
        for obs in static_obstacles:
            for r in range(obs['row1'], obs['row2'] + 1):
                for c in range(obs['col1'], obs['col2'] + 1):
                    static_occupied_coords.add((r, c))

        forbidden_coords = static_occupied_coords.union(path_to_avoid_coords)

        while q:
            current_block, moves = q.popleft()

            # 시작 위치가 아닌(moves>0) 첫 번째 유효 위치가 가장 가까운 '안전지대'임
            if moves > 0:
                return current_block, moves

            if moves > 5: continue

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                next_pos = block_moved(current_block, dr, dc)
                if (next_pos['row1'], next_pos['col1']) in visited: continue
                if not self._is_in_bounds(next_pos): continue

                # 다음 위치가 금지 구역을 침범하는지 확인
                next_coords = set((r, c) for r in range(next_pos['row1'], next_pos['row2'] + 1) for c in
                                  range(next_pos['col1'], next_pos['col2'] + 1))
                if not next_coords.isdisjoint(forbidden_coords):
                    continue

                visited.add((next_pos['row1'], next_pos['col1']))
                q.append((next_pos, moves + 1))

        return None  # 안전지대를 찾지 못함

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

        if not self._is_in_bounds(nxt_pos):
            reward -= 0.1  # 맵 밖으로 이동 시도
        else:
            # ✨ 1. 물리적 충돌을 최우선으로 확인
            colliding_idx = self._check_overlap(nxt_pos, self.gray_blocks)
            if colliding_idx is not None:
                # 규칙 1: 충돌 시 자동 재배치 실행
                target_block = self.gray_blocks[colliding_idx]
                reward += self._handle_relocation(colliding_idx, target_block)
                self.yellow_block = nxt_pos  # 재배치 후 이동 성공
            else:
                # 충돌이 없을 때만 다음 규칙 확인
                # ✨ 2. '미래 가상 영역' 침범 여부 확인
                future_virtual_area = self._get_virtual_area(nxt_pos)
                if self._check_overlap(future_virtual_area, self.gray_blocks) is not None:
                    # 규칙 2: 가상 영역 침범 시 페널티 부과
                    reward -= 0.2  # 불필요하게 접근한 것에 대한 페널티

                # 규칙 2, 3 모두 이동은 성공적으로 처리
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