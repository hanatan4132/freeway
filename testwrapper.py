import gymnasium as gym
import cv2
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import math
import os
import re
import json
import time
from trainDDQN import CNN_DQN
from cVAEIMPOROVE import ConditionalVAE_Lite
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py
from gymnasium.wrappers import TimeLimit

class WorldModel:
    def __init__(self, model_path, device):
        self.device = device
        self.vae_model = ConditionalVAE_Lite(in_channels=2, out_channels=1, latent_dim=128).to(device)
        
        # 使用兼容性載入方式
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            try:
                self.vae_model.load_state_dict(checkpoint['model_state_dict'])
            except (KeyError, TypeError):
                self.vae_model.load_state_dict(checkpoint)
            self.vae_model.eval()
            print(f"World model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"VAE model file not found: {model_path}")

    def predict(self, frame_t_minus_1_np, frame_t_np, action):
        """
        接收两个 [0,1] 範圍的 float NumPy 幀和一個動作，預測下一幀和獎勵。
        """
        self.vae_model.eval()
        with torch.no_grad():
            # 1. 將 NumPy 陣列轉換為 VAE 需要的 Tensor 格式 (無需 / 255.0)
            frame1 = torch.from_numpy(frame_t_minus_1_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
            frame2 = torch.from_numpy(frame_t_np).unsqueeze(0).unsqueeze(0).float().to(self.device)
            
            # 2. 合併成一個 batch
            state_tensor = torch.cat([frame1, frame2], dim=1)
            action_tensor = torch.tensor([[action]], dtype=torch.float32).to(self.device)
            
            # 3. 使用 VAE 進行預測
            pred_next_frame_tensor, pred_reward_tensor, _, _ = self.vae_model(state_tensor, action_tensor)
            
            # 4. 將預測結果轉換回 NumPy (無需 * 255.0)
            pred_next_frame_np = pred_next_frame_tensor.squeeze().cpu().numpy()
            pred_reward = pred_reward_tensor.item()
            #show_tensor_img(pred_next_frame_np,pred_reward)
            
            pred_r = pred_reward / 10
            if pred_reward < 7 :
                pred_r = 0.0
            
            return pred_next_frame_np, pred_r, False

def show_tensor_img(img, title):
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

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
# --- DDQN Agent (大部分無需修改) ---
class DDQNAgent:
    
    def __init__(self, env, state_shape, 
                 real_buffer_capacity=10000, virtual_buffer_capacity=50000,
                 real_batch_size=64, virtual_batch_size=64,
                 gamma=0.99, eps_start=1.0, eps_end=0.1, eps_decay=100000,
                 lr_real=1e-4, lr_virtual=1e-5):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.real_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_real)
        self.virtual_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_virtual)
        
        self.real_memory = ReplayBuffer(real_buffer_capacity)
        self.virtual_memory = ReplayBuffer(virtual_buffer_capacity)
        
        self.real_batch_size = real_batch_size
        self.virtual_batch_size = virtual_batch_size
        
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()
        

    def store_experience(self, state, action, reward, next_state, done, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        memory.push(state, action, reward, next_state, done)
        
    def learn(self, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        batch_size = self.virtual_batch_size if is_virtual else self.real_batch_size
        optimizer = self.virtual_optimizer if is_virtual else self.real_optimizer

        if len(memory) < batch_size: return
        
        states, actions, rewards, next_states, dones = memory.sample(batch_size)
        states = torch.from_numpy(states).to(self.device)
        next_states = torch.from_numpy(next_states).to(self.device)
        actions = torch.tensor(actions, device=self.device, dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, device=self.device, dtype=torch.float32).unsqueeze(1)

        current_q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    def save_model(self, filepath):
            """
            儲存 policy_net 的權重。

            Args:
                filepath (str): 模型儲存的路徑 (例如 'models/ddqn_freeway.pth')
            """
            # 確保目標資料夾存在
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            # 我們只儲存模型的 state_dict，這是 PyTorch 推薦的做法
            torch.save(self.policy_net.state_dict(), filepath)
            print(f"✅ DDQN model saved to {filepath}")
def plot_state_comparison(obs_stack, next_obs_stack, step_number, action):

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(f"Step: {step_number} | Action: {action}", fontsize=16)

    # --- 第一行: 繪製當前的 obs_stack ---
    for i in range(4):
        axes[0, i].imshow(obs_stack[i], cmap='gray')
        axes[0, i].set_title(f"Obs [t-{3-i}]")
        axes[0, i].axis('off')
    axes[0, 0].set_ylabel("Current State (obs)", fontsize=12, labelpad=10)


    # --- 第二行: 繪製得到的 next_obs_stack ---
    for i in range(4):
        axes[1, i].imshow(next_obs_stack[i], cmap='gray')
        axes[1, i].set_title(f"Next Obs [t-{3-i}+1]")
        axes[1, i].axis('off')
    axes[1, 0].set_ylabel("Next State (next_obs)", fontsize=12, labelpad=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
# --- 輔助函式與類別 (無需修改) ---
def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "_", name)
def save_experiment_results(steps_axis, mean_scores, std_scores, filename_prefix="experiment"):

    result = {
        "steps": steps_axis.tolist(),
        "mean": mean_scores.tolist(),
        "std": std_scores.tolist()
    }
    
    output_dir = "experiment_results_dynaddqn"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{filename_prefix}_{timestamp}.json"
    
    with open(filename, "w") as f:
        json.dump(result, f, indent=2)
        
    print(f"✅ 實驗結果已儲存至: {filename}")
    return output_dir, f"{filename_prefix}_{timestamp}"


class ReplayBuffer:
    def __init__(self, capacity): self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done): self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return np.array(states), actions, rewards, np.array(next_states), dones
    def __len__(self): return len(self.buffer)

def plot_avg_reward(step_points, avg_rewards_list, exp_name):
    
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})")
    plt.xlabel("Total Steps")
    plt.ylabel("Average Reward (of episodes since last plot)")
    plt.plot(step_points, avg_rewards_list, marker='o', linestyle='-')
    plt.grid(True)
    plt.pause(0.001) # 用於即時更新


# --- 核心實驗函式 (Dyna-DDQN 版本) ---
def run_dynaddqn_experiment(exp_name, world_model, planning_steps):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- 參數設定 ---
    # 【修改】以總步數作為訓練終點，並設定虛擬回合長度
    MAX_TOTAL_STEPS = 1000000       # 外部訓練總步數
    VIRTUAL_EPISODE_STEPS = 2000 # 每個虛擬回合的長度
    LOG_EVERY_STEPS = 10000         # 每 5000 步記錄並繪圖一次
    
    FRAME_STACK_SIZE = 4
    STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 100000
    TARGET_UPDATE_FREQ = 5000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4

    # --- 【核心修改】環境建立與 Wrapper 套用 ---
    # 1. 基礎環境
    env = gym.make("ALE/Freeway-v5", render_mode="rgb_array", frameskip=1, mode=1, difficulty=0)

    # 2. 數據淨化 Wrapper (靠內)
    env = CleanResetFrameWrapper(env)
    
    # 3. 畫面預處理與動作重複
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)

    # 4. 【新位置】獎勵塑造 Wrapper
    env = FreewayLaneRewardWrapper(env, debug=False)

    # 5. 虛擬回合 Wrapper (靠外)
    env = VirtualEpisodeWrapper(env, max_steps=VIRTUAL_EPISODE_STEPS)
    
    # 6. 幀堆疊 (最外)
    env = FrameStackObservation(env, 4)

    
    # Agent 的建立保持不變
    agent = DDQNAgent(
    env, state_shape=STATE_SHAPE,
    real_buffer_capacity=REAL_BUFFER_CAPACITY, virtual_buffer_capacity=VIRTUAL_BUFFER_CAPACITY,
    real_batch_size=BATCH_SIZE_REAL, virtual_batch_size=BATCH_SIZE_VIRTUAL,
    lr_real=LEARNING_RATE_REAL, lr_virtual=LEARNING_RATE_VIRTUAL,
    gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY
    )
    
    # 【修改】用於記錄繪圖數據的列表
    plot_step_points = []
    plot_avg_rewards = []

# 用於計算在一個記錄間隔內完成的 episode 的平均獎勵
    rewards_since_last_log = []
    
    total_steps = 0
    episode_count = 0
    
    # 主迴圈改為基於 total_steps，這部分邏輯已正確
    while total_steps < MAX_TOTAL_STEPS:
        state, info = env.reset()
        episode_reward = 0
        done = False
        episode_count += 1

        while not done:
            # 您的內部迴圈邏輯完全不需要改變，因為 Wrapper 已經處理好了複雜性
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated # 'done' 現在由 VirtualEpisodeWrapper 控制
            #print(reward)
            # 2. 將真實經驗存入 real_memory
            agent.store_experience(state, action, reward, next_state, done, is_virtual=False)

            
            if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
                agent.learn(is_virtual=False)
            
            # --- 您的 Dyna-Q 規劃邏輯 (我先保持註解狀態) ---
            
            '''
                if total_steps % (4 * 4)== 0 :
                    planning_sample = agent.real_memory.sample(1)
                    planning_states_batch, _, _, _, _ = planning_sample
                    single_planning_state_np = planning_states_batch[0]
    
                    frame_t_minus_1_np = single_planning_state_np[-2]
                    frame_t_np = single_planning_state_np[-1]
                
                    nodes = [(single_planning_state_np, frame_t_minus_1_np, frame_t_np)]
                
                new_nodes = []
                for current_planning_state_np, frame_t_minus_1_np, frame_t_np in nodes:
                    for p_action in range(agent.num_actions):
                        p_action_tensor = torch.tensor([p_action]).to(agent.device)
                        pred_next_frame_np, pred_reward, pred_done = world_model.predict(
                            frame_t_minus_1_np, frame_t_np, p_action_tensor
                        )
                        pred_next_state_np = np.roll(current_planning_state_np, -1, axis=0)
                        pred_next_state_np[-1, :, :] = pred_next_frame_np
                        
                        #if(pred_reward>0.5):
                            #show_tensor_img(pred_next_frame_np,pred_reward)
                            
                        agent.store_experience(
                            current_planning_state_np, p_action, pred_reward, 
                            pred_next_state_np, pred_done, is_virtual=True # pred_done 現在總是 False
                        )

                        new_nodes.append((pred_next_state_np, frame_t_np, pred_next_frame_np))
                            
                nodes = new_nodes 
            
            # 5. 從虛擬經驗中學習
            if total_steps >= LEARNING_STARTS and total_steps % (4 * 13) == 0:
                 agent.learn(is_virtual=True)
            '''
            

            state = next_state

            episode_reward += reward
            total_steps += 1
    
            # 4. 更新目標網路
            if total_steps >= LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0 :
                agent.update_target_network()

            # 【修改】基於步數的日誌記錄和繪圖
            if total_steps % LOG_EVERY_STEPS == 0 and total_steps > 0:
                # 檢查自上次記錄以來是否有 episode 完成
                if rewards_since_last_log:
                    avg_reward = np.mean(rewards_since_last_log)
                else:
                    # 如果這個區間內剛好沒有 episode 結束，可以用 None 或上一個值
                    avg_reward = plot_avg_rewards[-1] if plot_avg_rewards else 0.0

                plot_step_points.append(total_steps)
                plot_avg_rewards.append(avg_reward)
                
                # 清空，為下一個記錄間隔做準備
                rewards_since_last_log = []
                
                print(f"Run: {exp_name} | Steps: {total_steps}/{MAX_TOTAL_STEPS} | Episodes: {episode_count} | "
                      f"Avg Rew (last interval): {avg_reward:.2f} | EPS: {agent.current_epsilon:.4f}")
                
                # 呼叫新的繪圖函式
                plot_avg_reward(plot_step_points, plot_avg_rewards, exp_name)

            # 如果 episode 結束，則跳出內部迴圈
            if done:
                break
    
        # --- Episode 結束後的處理 ---
        # 將完成的 episode 獎勵加入到待計算平均的列表中
        rewards_since_last_log.append(episode_reward)
    model_save_path = f"ddqn_models/{exp_name}_final_{total_steps}_steps.pth"
    agent.save_model(model_save_path)
    print(f"--- Experiment {exp_name} finished at {total_steps} steps. ---")
    plt.ioff() # 關閉即時繪圖
    # 【修改】返回步數和對應的獎勵，用於最終的總結繪圖
    return plot_step_points, plot_avg_rewards



# --- 主程式：執行多次 Dyna-DDQN 實驗 ---
if __name__ == "__main__":
    # 【修改】更新實驗名稱和模型路徑
    EXPERIMENT_NAME = "Freeway_Dyna_DDQN_testWrapper"
    NUM_RUNS = 3 # 【註】建議先設為 1 進行測試
    AVERAGING_WINDOW = 10
    
    # --- Dyna-Q 超參數 ---
    PLANNING_STEPS = 5 # 每個真實步驟後進行的模擬步驟數
    # 【修改】!! 重要 !! 您必須先在 Freeway 環境上訓練一個 CVAE 模型，並將路徑指向它
    VAE_MODEL_PATH = "checkpoints_vae_improved/best_-1.pth" 

    # --- 分離的超參數 (Atari 的設定可能需要調整) ---
    REAL_BUFFER_CAPACITY = 20000
    VIRTUAL_BUFFER_CAPACITY = 20000
    BATCH_SIZE_REAL = 64
    BATCH_SIZE_VIRTUAL = 32
    LEARNING_RATE_REAL = 0.0001
    LEARNING_RATE_VIRTUAL = 0.00003

    # --- 執行實驗 ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"錯誤：找不到 VAE 模型檔案於 {VAE_MODEL_PATH}")
        print("請先訓練一個適用於 Freeway 環境的 CVAE 模型，並將路徑指定給 VAE_MODEL_PATH。")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device)
        
        all_runs_rewards = []
        all_runs_steps = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)
    
        for i in range(NUM_RUNS):
            print(f"\n{'='*15} Starting Run {i + 1}/{NUM_RUNS} {'='*15}")
            run_name = f"Run_{i + 1}"
            
            # 【修改】接收新的回傳值 (steps, rewards)
            step_points, scores_for_one_run = run_dynaddqn_experiment(
                run_name, 
                world_model, 
                PLANNING_STEPS
            )
            all_runs_steps.append(step_points)
            all_runs_rewards.append(scores_for_one_run)
        
        print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
        
        # 【修改】數據對齊與平均邏輯
        # 由於步數記錄點可能略有不同，我們需要對數據進行插值以在共同的 x 軸上對齊
        # 1. 創建一個共同的 x 軸 (steps_axis)
        # 我們可以取所有運行中最長的步數列表作為基準，或創建一個標準化的軸
        max_steps = max(steps[-1] for steps in all_runs_steps if steps)
        # 以 LOG_EVERY_STEPS (在 run_dynaddqn_experiment 中定義) 為間隔創建標準 x 軸
        LOG_EVERY_STEPS = 2000 # 確保此處的值與函式內的值一致
        common_steps_axis = np.arange(LOG_EVERY_STEPS, max_steps + 1, LOG_EVERY_STEPS)
    
        # 2. 對每次運行的獎勵數據進行插值
        aligned_rewards = []
        for i in range(NUM_RUNS):
            # 使用 numpy.interp 進行線性插值
            # 它會根據 common_steps_axis 的點，在原始的 (step_points, rewards) 上找到對應的 y 值
            if all_runs_steps[i] and all_runs_rewards[i]:
                 aligned_rewards.append(np.interp(common_steps_axis, all_runs_steps[i], all_runs_rewards[i]))
    
        # 3. 計算平均值和標準差
        aligned_rewards_np = np.array(aligned_rewards)
        mean_rewards = np.mean(aligned_rewards_np, axis=0)
        std_rewards = np.std(aligned_rewards_np, axis=0)
        
        # 【修改】呼叫新的 save_experiment_results 函式，傳入 steps 數據
        output_dir, file_basename = save_experiment_results(
            common_steps_axis, mean_rewards, std_rewards, filename_prefix=safe_exp_name
        )
        
        # 【修改】最終繪圖邏輯
        plt.figure(figsize=(12, 7))
        plt.plot(common_steps_axis, mean_rewards, label=f'Mean Reward (over {NUM_RUNS} runs)', color='purple')
        plt.fill_between(common_steps_axis, mean_rewards - std_rewards, mean_rewards + std_rewards, 
                         color='purple', alpha=0.2, label='±1 Std Dev')
        
        plt.title(f"Dyna-DDQN Performance on Freeway\n({EXPERIMENT_NAME})")
        plt.xlabel("Total Steps")
        plt.ylabel(f"Average Reward") # Y 軸是區間內的平均 episode 獎勵
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        plot_filename = f"{output_dir}/{file_basename}_plot.png"
        plt.savefig(plot_filename)
        print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
        
        plt.show()
        print("全部流程完成！")