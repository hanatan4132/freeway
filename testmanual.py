import gymnasium as gym
import pygame
import time
import ale_py
import numpy as np
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

# ==============================================================================
# --- 1. 您的所有 Wrapper 類別定義 (無需修改) ---
# CleanResetFrameWrapper, VirtualEpisodeWrapper, FreewayLaneRewardWrapper
# ... (請將您上面提供的三個 Wrapper 類別定義放在這裡) ...
class CleanResetFrameWrapper(gym.Wrapper):
    """
    這個 Wrapper 用於淨化 CVAE 的訓練數據。
    - 得分時，立即結束回合 (terminated=True)。
    - 關鍵：結束時的 next_obs 是得分前的最後一幀，而不是重置幀。
    - 撞車時，保持原始的重置幀。
    """
    def __init__(self, env):
        super().__init__(env)
        self.last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # 由於 FrameStack 可能在外部，這裡的 obs 可能已經是堆疊好的
        self.last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        next_obs_to_return = obs
        
        if reward > 0: # 偵測到得分
            terminated = True
            # 返回得分前的最後一幀畫面
            next_obs_to_return = self.last_obs 
            info['goal_reached'] = True
        self.last_obs = obs
        
        return next_obs_to_return, reward, terminated, truncated, info

class VirtualEpisodeWrapper(gym.Wrapper):
    """
    將多個短回合拼接成一個長的虛擬回合，同時確保 step 回傳的 next_obs
    與底層 Wrapper (如 CleanResetFrameWrapper) 保持一致。
    """
    def __init__(self, env, max_steps):
        super().__init__(env)
        self.max_steps = max_steps
        self.current_steps_in_virtual_episode = 0
        # 【新增】一個標誌，用於判斷是否需要在下一次 step 開始時重置內部環境
        self.internal_reset_needed = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.current_steps_in_virtual_episode = 0
        self.internal_reset_needed = False
        return obs, info

    def step(self, action):
        # 【核心修改】在 step 開始時，檢查是否需要重置
        if self.internal_reset_needed:

            self.env.reset()
            self.internal_reset_needed = False
            
        # 正常執行來自底層環境的 step
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self.current_steps_in_virtual_episode += 1
        
        # 判斷整個虛擬回合是否結束
        is_virtual_episode_over = self.current_steps_in_virtual_episode >= self.max_steps
        
        # 檢查內部回合是否結束 (例如，得了1分)
        if terminated:
            # 設置標誌，告訴我們在 *下一次* step 時需要重置
            self.internal_reset_needed = True

        return obs, reward, False, is_virtual_episode_over, info
class FreewayLaneRewardWrapper(gym.Wrapper):
    def __init__(self, env,
                 lane_y = [6, 20, 37, 53, 70, 84, 102, 117, 134, 149, 165],
                 lane_reward=5,
                 goal_reward_multiplier=50,
                 collision_process_penalty=-1,
                 player_y_ram_addr=14,
                 debug=True):
        super().__init__(env)
        self.lane_y = lane_y[:]
        self.lane_reward = lane_reward
        self.goal_reward_multiplier = goal_reward_multiplier
        self.collision_process_penalty = collision_process_penalty
        self.player_y_ram_addr = player_y_ram_addr
        self.debug = debug

        self.visited_lanes = set()
        self.previous_y = None
        self.in_collision_state = False

        self._ale = self._get_ale()
        if self._ale is None:
            raise AttributeError("Could not find the ALE environment to access RAM.")
        if self.debug:
            print("--- FreewayLaneRewardWrapper is active (Debug Mode) ---")

    # ... (_get_ale, get_ram, reset 方法保持不變) ...
    def _get_ale(self):
        env = self.env
        while hasattr(env, 'env'):
            if hasattr(env, 'ale'): return env.ale
            env = env.env
        if hasattr(env, 'ale'): return env.ale
        return None

    def get_ram(self):
        return self._ale.getRAM()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        ram = self.get_ram()
        current_y = int(ram[self.player_y_ram_addr])
        self.previous_y = current_y
        self.visited_lanes.clear()
        self.in_collision_state = False
        if self.debug:
            print(f"\n[Wrapper Reset] Player Y set to {current_y}. Visited lanes cleared.")
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        ram = self.get_ram()
        current_y = int(ram[self.player_y_ram_addr])
        shaped_reward = 0.0
        
        if info.get('goal_reached', False):
            bonus = original_reward * self.goal_reward_multiplier
            shaped_reward += bonus
            if self.debug:
                print(f"\n[GOAL DETECTED VIA INFO] Original reward {original_reward}, bonus {bonus} added.")
            
            # 终点事件优先，直接更新 Y 并返回，不进行后续判断
            self.previous_y = current_y
            return obs, shaped_reward, terminated, truncated, info

        # --- 如果不是终点事件，才执行正常的碰撞和过车道逻辑 ---
        y_change = current_y - self.previous_y if self.previous_y is not None else 0
        action_down = (action == 2)
        
        # 條件 1: 進入碰撞狀態
        # 如果 Agent 沒有命令後退，但 Y 值卻在減少，這就是碰撞
        if not self.in_collision_state and y_change < 0 and not action_down:
            self.in_collision_state = True
            shaped_reward += self.collision_process_penalty
            if self.debug:
                print(f"\n[COLLISION START] Forced move down! Y: {self.previous_y} -> {current_y}. Action was not DOWN.")
                
        # 條件 2: 處於碰撞狀態中
        if self.in_collision_state:
            #shaped_reward += self.collision_process_penalty
            if self.debug:
                print(f"[Collision process] Y={current_y}, penalty={self.collision_process_penalty}")
            
            # 條件 3: 退出碰撞狀態
            # 當 Y 值停止減少時，碰撞過程結束
            if y_change >= 0:
                self.in_collision_state = False
                if self.debug:
                    print(f"[COLLISION END] Y stable/increasing at {current_y}")
        
        # --- 原有獎勵邏輯，僅在非碰撞狀態下計算 ---
        if not self.in_collision_state:
            # 1) 向上跨過新車道
            if y_change > 0:
                for i, y in enumerate(self.lane_y):
                    if (self.previous_y < y) and (current_y >= y) and (i not in self.visited_lanes):
                        shaped_reward += self.lane_reward
                        self.visited_lanes.add(i)
                        if self.debug:
                            print(f"\n[LANE CROSSED] Passed lane {i} (Y={y}). +{self.lane_reward} reward.")
            
            # 2) 終點獎勵
            

        self.previous_y = current_y
        return obs, shaped_reward, terminated, truncated, info
# ==============================================================================
# --- 2. 主執行程式 ---
# ==============================================================================

if __name__ == '__main__':
    # 為了手動測試，我們暫時簡化一些參數
    VIRTUAL_EPISODE_STEPS = 5000 

    # --- 【核心修改】正確的 Wrapper 套用順序 ---
    # 1. 基礎環境
    env = gym.make("ALE/Freeway-v5", render_mode="human", frameskip=1, mode=1, difficulty=0)

    # 2. 數據淨化 Wrapper (靠內)
    env = CleanResetFrameWrapper(env)
    
    # 3. 畫面預處理與動作重複
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)

    # 4. 【新位置】獎勵塑造 Wrapper
    env = FreewayLaneRewardWrapper(env, debug=True)

    # 5. 虛擬回合 Wrapper (靠外)
    env = VirtualEpisodeWrapper(env, max_steps=VIRTUAL_EPISODE_STEPS)
    
    # 6. 幀堆疊 (最外)
    env = FrameStackObservation(env, 4)

    # --- 安全地獲取 Wrapper 實例 ---
    # 我們需要解包來找到我們的自訂 Wrapper 以讀取其內部狀態
    reward_wrapper = env.env.env # 解包 FrameStack -> VirtualEpisode
    assert isinstance(reward_wrapper, FreewayLaneRewardWrapper), "Could not find FreewayLaneRewardWrapper at the expected location."

    pygame.init()
    pygame.display.set_caption("Freeway - Manual Control with Shaped Rewards")

    obs, info = env.reset()
    done = False
    clock = pygame.time.Clock()
    total_episode_reward = 0

    print("\n--- Controls ---")
    print("HOLD UP/DOWN ARROW: Move")
    print("Press ESC or close the window to quit.")
    print("------------------")

    while not done:
        action = 0
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]: action = 1
        elif keys[pygame.K_DOWN]: action = 2
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                done = True
        
        obs, shaped_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_episode_reward += shaped_reward

        # --- 【核心修改】安全地從 Wrapper 實例中讀取屬性 ---
        player_y_pos = reward_wrapper.previous_y
        in_collision = reward_wrapper.in_collision_state
        
        print_out = (
            f"Player Y: {player_y_pos:<3} | "
            f"Shaped Reward: {shaped_reward:<+6.2f} | "
            f"Total Reward: {total_episode_reward:<8.2f} | "
            f"In Collision: {'YES' if in_collision else 'NO'}"
        )
        print(print_out, end='\r')
        
        if done:
            print(f"\nVirtual Episode finished. Final Score: {total_episode_reward:.2f}")
            time.sleep(2)
            obs, info = env.reset()
            total_episode_reward = 0
            done = False
        
        clock.tick(60)

    env.close()
    pygame.quit()
    print("\nProgram exited.")