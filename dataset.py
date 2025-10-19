import gymnasium as gym
import numpy as np
import os
import torch
import torch.nn as nn
from collections import deque
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from trainDDQN import CNN_DQN  # 你原本的 DQN 架構
import ale_py
import matplotlib.pyplot as plt
# --- 環境 & 設定 ---
DATASET_PATH = "reward_shaped.npz"
DQN_MODEL_PATH = "ddqn_models/mode1diff1.pth"


NUM_EPISODES_TO_COLLECT = 100
MAX_FRAMES_PER_EPISODE = 2000 # 由於得1分就結束，可以縮短這個值

FRAME_STACK_SIZE = 4
STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)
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
                 # 【修改】改回單次的碰撞懲罰
                 collision_penalty=-1.0, 
                 player_y_ram_addr=14,
                 debug=True):
        super().__init__(env)
        self.lane_y = lane_y[:]
        self.lane_reward = lane_reward
        self.goal_reward_multiplier = goal_reward_multiplier
        # --- 使用新的懲罰參數 ---
        self.collision_penalty = collision_penalty
        
        self.player_y_ram_addr = player_y_ram_addr
        self.debug = debug

        self.visited_lanes = set()
        self.previous_y = None

        self._ale = self._get_ale()
        if self._ale is None:
            raise AttributeError("Could not find the ALE environment to access RAM.")
        if self.debug:
            print("--- FreewayLaneRewardWrapper (Instant Collision Mode) is active ---")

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
        if self.debug:
            print(f"\n[Wrapper Reset] Player Y set to {current_y}. Visited lanes cleared.")
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        ram = self.get_ram()
        current_y = int(ram[self.player_y_ram_addr])
        shaped_reward = 0.0

        # --- 【全新、簡化的獎勵邏輯】 ---

        # 1. 最高優先級：檢查是否到達終點
        if info.get('goal_reached', False):
            bonus = original_reward * self.goal_reward_multiplier
            shaped_reward += bonus
            if self.debug:
                print(f"\n[GOAL DETECTED] Original reward {original_reward}, bonus {bonus} added.")
        
        # 2. 如果不是終點，再檢查是否發生了碰撞
        else:
            y_change = current_y - self.previous_y if self.previous_y is not None else 0
            start_y = self.lane_y[0]
            
            # 碰撞定義：Y 值大幅下降，回到了起點附近
            # y_drop > 5 確保是大幅下降，而不只是主動後退
            if (self.previous_y is not None) and (current_y <= start_y + 1) and ((self.previous_y - current_y) > 5):
                shaped_reward += self.collision_penalty
                if self.debug:
                    print(f"\n[COLLISION DETECTED] Y dropped from {self.previous_y} to {current_y}. Penalty {self.collision_penalty} applied.")
            
            # 3. 如果既不是終點也不是碰撞，才計算過車道獎勵
            else:
                if y_change > 0:
                    for i, y in enumerate(self.lane_y):
                        if (self.previous_y < y) and (current_y >= y) and (i not in self.visited_lanes):
                            shaped_reward += self.lane_reward
                            self.visited_lanes.add(i)
                            if self.debug:
                                print(f"\n[LANE CROSSED] Passed lane {i} (Y={y}). +{self.lane_reward} reward.")

        # 更新 previous_y 以供下一次 step 使用
        self.previous_y = current_y
        return obs, shaped_reward, terminated, truncated, info
def show_tensor_img(img, title):
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()
class DataCollector:
    def __init__(self, env, mode="random", dqn_model_path=None):
        self.env = env
        self.mode = mode
        self.dataset = {
            's_t': [], 's_t_plus_1': [], 'a_t': [],
            's_t_plus_2': [], 'r_t_plus_1': []
        }

        if self.mode == "dqn":
            if not dqn_model_path or not os.path.exists(dqn_model_path):
                raise FileNotFoundError(f"DQN 模型檔案未找到: {dqn_model_path}")
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_actions = self.env.action_space.n

            self.dqn_model = CNN_DQN(STATE_SHAPE, num_actions).to(self.device)
            self.dqn_model.load_state_dict(torch.load(dqn_model_path, map_location=self.device))
            self.dqn_model.eval()
            print(f"DQN model loaded successfully from {dqn_model_path} on {self.device}.")

    def _dqn_action(self, state, eps=0.3):
        """使用 DQN 模型決定動作 (state shape: (4,84,84)) + ε-greedy"""
        if np.random.rand() < eps:
            #print(self.env.action_space.sample())
            return self.env.action_space.sample()
        
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
            q_values = self.dqn_model(state_tensor)
            return q_values.max(1)[1].item()

    def choose_action(self, state):
        if self.mode == "random":
            return self.env.action_space.sample()
        elif self.mode == "dqn":
            return self._dqn_action(state)
        else:
            raise NotImplementedError

    def collect_episode(self, max_frames):
        state, info = self.env.reset()
        done = False
        frame_count = 0
        
        # 【修改】簡化日誌記錄
        episode_score = 0
        
        while not done and frame_count < max_frames:
            action = self.choose_action(state)
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # --- 【核心邏輯修改】 ---
            # 我們的目標是為 CVAE 創建 (s_t, s_{t+1}, a_t) -> (s_{t+2}, r_{t+1}) 的樣本
            # state 是 t-3, t-2, t-1, t 時刻的幀堆疊
            # next_state 是 t-2, t-1, t, t+1 時刻的幀堆疊
            
            # 所以，CVAE 的輸入應該是：
            frame_t_minus_1 = next_state[-3] # t-1 時刻的幀
            frame_t = next_state[-2]         # t   時刻的幀
            action_t = action           # t   時刻的動作
            
            # CVAE 的預測目標應該是：
            frame_t_plus_1 = next_state[-1] # t+1 時刻的幀
            
            if reward == 0 and np.random.rand() > 0.7:
                #print(clipped_reward)
                state = next_state
                #frame_count += 1
                #total_reward += reward
                continue
            reward = reward * 10
            '''if reward != 0:
                show_tensor_img(frame_t_minus_1, reward)
                show_tensor_img(frame_t,reward)
                show_tensor_img(frame_t_plus_1, reward)'''
            # (可選) 數據過濾：可以只儲存有事件發生的樣本，或按比例儲存
            # 為了簡單起見，我們先儲存所有樣本
            self.dataset['s_t'].append(frame_t_minus_1)
            self.dataset['s_t_plus_1'].append(frame_t)
            self.dataset['a_t'].append(action_t)
            self.dataset['s_t_plus_2'].append(frame_t_plus_1)
            self.dataset['r_t_plus_1'].append(reward)
            
            state = next_state
            frame_count += 1
            episode_score += reward

        print(f"Episode finished. Final Score: {episode_score}, Frames: {frame_count}")

    def save_data(self, path):
        if not self.dataset['a_t']:
            print("No new data collected. Skipping save.")
            return

        new_data = {}
        for key, value in self.dataset.items():
            if key.startswith('s_'):
                dtype = np.float32
            elif key.startswith('a_'):
                dtype = np.int8
            else:
                dtype = np.float32
            new_data[key] = np.array(value, dtype=dtype)

        if os.path.exists(path):
            with np.load(path) as old_data:
                final_data = {key: np.concatenate([old_data[key], new_data[key]]) for key in new_data.keys()}
            print("Merged new data with existing dataset.")
        else:
            final_data = new_data
            print("Creating new dataset file.")

        np.savez_compressed(path, **final_data)
        print(f"Dataset saved to {path}. Total s_t shape: {final_data['s_t'].shape}")


if __name__ == '__main__':
    # --- 【核心修改】環境建立與 Wrapper 套用 ---
    
    # 1. 基礎環境
    env = gym.make("ALE/Freeway-v5", render_mode="rgb_array", frameskip=1, mode=1, difficulty=1)

    # 2. 【新增】數據淨化 Wrapper (靠內)
    # 這個 Wrapper 確保每次得分後，內部回合結束，並回傳乾淨的幀
    env = CleanResetFrameWrapper(env)
    
    # 3. 畫面預處理與動作重複
    # 這裡的 frame_skip 會影響數據的時間解析度
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
    env = FreewayLaneRewardWrapper(env, debug=False)
    # 4. 幀堆疊 (最外)
    env = FrameStackObservation(env, 4)

    # --- 後續邏輯不變 ---
    mode = input("Choose mode (dqn/random): ").strip().lower()
    if mode not in ["dqn", "random"]:
        print("Invalid mode selected. Exiting.")
        exit()

    collector = DataCollector(env, mode=mode, dqn_model_path=DQN_MODEL_PATH)

    try:
        for i in range(NUM_EPISODES_TO_COLLECT):
            print(f"\n--- Starting Episode {i + 1}/{NUM_EPISODES_TO_COLLECT} ---")
            collector.collect_episode(MAX_FRAMES_PER_EPISODE)
    finally:
        collector.save_data(DATASET_PATH)
        env.close()
