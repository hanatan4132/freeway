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

# ====================================================================
# <<< NEW: 從 CURIOSITY.py 移植過來的 WorldModel >>>
# 這個 WorldModel 包含一個 predict_batch 方法，用於批次預測
# ====================================================================
class WorldModel:
    def __init__(self, model_path, device):
        self.device = device
        self.vae_model = ConditionalVAE_Lite(in_channels=2, out_channels=1, latent_dim=128).to(device)
        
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

    def predict_batch(self, state_batch, action_batch):
        self.vae_model.eval()
        with torch.no_grad():
            # 提取最後兩幀 (t-1 and t) 以餵給 VAE
            vae_input = state_batch[:, -2:, :, :]
            pred_next_frames, pred_rewards, _, _ = self.vae_model(vae_input, action_batch)

            # 縮放
            processed_rewards = pred_rewards / 10.0
            
        return pred_next_frames, processed_rewards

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
        
        # 【核心修改】將所有返回的元素都轉換為 NumPy 陣列
        return (
            np.array(states, dtype=np.float32), 
            np.array(actions, dtype=np.int64),      # 動作通常是整數
            np.array(rewards, dtype=np.float32),    # 獎勵是浮點數
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.bool_)         # Done 標誌是布林值
        )
    def __len__(self): return len(self.buffer)

def plot_avg_reward(step_points, avg_rewards_list, exp_name):
    
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})")
    plt.xlabel("Total Steps")
    plt.ylabel("Average Reward (of episodes since last plot)")
    plt.plot(step_points, avg_rewards_list, marker='o', linestyle='-')
    plt.grid(True)
    plt.pause(0.001) # 用於即時更新

# ... (其他輔助函式) ...

# --- DDQN Agent (保持不變) ---
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 real_buffer_capacity, virtual_buffer_capacity,
                 # 【修改】批次大小現在是混合批次的總大小
                 batch_size, 
                 gamma, eps_start, eps_end, eps_decay, 
                 # 【修改】只有一個學習率
                 lr):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 【修改】只有一個優化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        
        self.real_memory = ReplayBuffer(real_buffer_capacity)
        self.virtual_memory = ReplayBuffer(virtual_buffer_capacity)
        
        # 【修改】儲存總批次大小
        self.batch_size = batch_size
        
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(-1. * self.steps_done / self.eps_decay)
    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(np.array(state, dtype=np.float32)).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()
    def store_experience(self, state, action, reward, next_state, done, is_virtual=False):
        memory = self.virtual_memory if is_virtual else self.real_memory
        memory.push(state, action, reward, next_state, done)
    def learn_from_mixed_batch(self, states, actions, rewards, next_states, dones):
        """
        從一個已經混合好的 mini-batch 數據上進行學習。
        """
        # 將 NumPy 數據轉換為 PyTorch Tensor
        states = torch.from_numpy(states).float().to(self.device)
        next_states = torch.from_numpy(next_states).float().to(self.device)
        actions = torch.tensor(actions, device=self.device, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32).unsqueeze(1)
        dones = torch.tensor(dones, device=self.device, dtype=torch.float32).unsqueeze(1)

        # 標準的 DDQN 損失計算
        current_q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        loss = nn.SmoothL1Loss()(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.policy_net.state_dict(), filepath)
        print(f"✅ DDQN model saved to {filepath}")

# ===================================================================
# <<< REPLACED: 核心實驗函式，現在運行 DDQN + Curiosity >>>
# ===================================================================
def run_curiosity_experiment(exp_name, world_model):
    print(f"--- Starting Experiment: {exp_name} (with Curiosity) ---")
    plt.ion()

    # --- 參數設定 (從 testwrapperdiff1.py 中沿用) ---
    MAX_TOTAL_STEPS = 720000
    VIRTUAL_EPISODE_STEPS = 2000
    LOG_EVERY_STEPS = 2000
    MINIBATCH_M = 64            # 總批次大小 (例如 32+32)
    PROPORTION_G = 0.5 
    FRAME_STACK_SIZE = 4
    STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 75000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4
    
    # --- 環境建立與 Wrapper 套用 (與 testwrapperdiff1.py 完全相同) ---
    env = gym.make("ALE/Freeway-v5", render_mode="rgb_array", frameskip=1, mode=1, difficulty=1)
    env = CleanResetFrameWrapper(env)
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
    env = FreewayLaneRewardWrapper(env, debug=False)
    env = VirtualEpisodeWrapper(env, max_steps=VIRTUAL_EPISODE_STEPS)
    env = FrameStackObservation(env, 4)

    # Agent 的建立 (使用 testwrapperdiff1.py 的參數)
    agent = DDQNAgent(
        env, state_shape=STATE_SHAPE,
        real_buffer_capacity=REAL_BUFFER_CAPACITY, 
        virtual_buffer_capacity=VIRTUAL_BUFFER_CAPACITY,
        batch_size=MINIBATCH_M, # 總批次大小
        lr=LEARNING_RATE_REAL,  # 只有一個學習率
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY
    )
    
    # --- 日誌記錄變數 (保持不變) ---
    plot_step_points, avg_rewards_for_plot, rewards_since_last_log = [], [], []
    total_steps, episode_count = 0, 0
    
    while total_steps < MAX_TOTAL_STEPS:
        state, info = env.reset()
        episode_reward = 0
        done = False
        episode_count += 1

        while not done:
            # 1. 真實互動 (不變)
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store_experience(state, action, reward, next_state, done, is_virtual=False)
            
            # 2. 好奇心驅動的虛擬經驗生成 (不變)
            if total_steps >= LEARNING_STARTS:
                if len(agent.real_memory) >= BATCH_SIZE_REAL:
                    s_batch_real, a_batch_real, r_batch_real, s_next_batch_real, _ = agent.real_memory.sample(BATCH_SIZE_REAL)
                    
                    s_batch_t = torch.from_numpy(s_batch_real).float().to(agent.device)
                    a_batch_t = torch.from_numpy(a_batch_real).unsqueeze(1).float().to(agent.device)

                    pred_frames_t, pred_rewards_t = world_model.predict_batch(s_batch_t, a_batch_t)
                    
                    pred_frames_np = pred_frames_t.cpu().numpy()
                    pred_rewards_np = pred_rewards_t.cpu().numpy().squeeze()
                    actual_next_frames_np = s_next_batch_real[:, -1:, :, :]

                    for i in range(len(s_batch_real)):
                        frame_mse = np.mean((pred_frames_np[i] - actual_next_frames_np[i])**2)
                        reward_mse = (pred_rewards_np[i] - r_batch_real[i])**2
                        e_t = 0.5 * (frame_mse + reward_mse)
                        r_intrinsic = float(pred_rewards_np[i]) + BETA_INTRINSIC * float(e_t)
                        pred_s_next = np.roll(s_batch_real[i], -1, axis=0)
                        pred_s_next[-1, :, :] = pred_frames_np[i].squeeze()
                        agent.store_experience(s_batch_real[i], int(a_batch_real[i]), r_intrinsic, pred_s_next, False, is_virtual=True)

            # --- <<< NEW: 混合採樣與統一學習 >>> ---
            if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
                # 計算從每個緩衝區中採樣的數量
                num_from_virtual = int(agent.batch_size * PROPORTION_G)
                num_from_real = agent.batch_size - num_from_virtual
                
                s_b, a_b, r_b, s_n_b, d_b = [], [], [], [], []

                # 從真實緩衝區採樣
                if num_from_real > 0 and len(agent.real_memory) >= num_from_real:
                    s, a, r, sn, d = agent.real_memory.sample(num_from_real)
                    s_b.append(s); a_b.append(a); r_b.append(r); s_n_b.append(sn); d_b.append(d)

                # 從虛擬緩衝區採樣
                if num_from_virtual > 0 and len(agent.virtual_memory) >= num_from_virtual:
                    s, a, r, sn, d = agent.virtual_memory.sample(num_from_virtual)
                    s_b.append(s); a_b.append(a); r_b.append(r); s_n_b.append(sn); d_b.append(d)

                # 如果成功採樣到數據，則合併並學習
                if len(s_b) > 0:
                    # 合併成一個大的 mini-batch
                    s_batch_mixed = np.concatenate(s_b, axis=0)
                    a_batch_mixed = np.concatenate(a_b, axis=0)
                    r_batch_mixed = np.concatenate(r_b, axis=0)
                    snext_batch_mixed = np.concatenate(s_n_b, axis=0)
                    d_batch_mixed = np.concatenate(d_b, axis=0)

                    # 使用統一的 learn 方法進行學習
                    agent.learn_from_mixed_batch(
                        s_batch_mixed, a_batch_mixed, r_batch_mixed, snext_batch_mixed, d_batch_mixed
                    )
            
            # --- 迴圈更新 (保持不變) ---
            state = next_state
            episode_reward += reward
            total_steps += 1
    
            if total_steps >= LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0 :
                agent.update_target_network()

            if total_steps % LOG_EVERY_STEPS == 0 and total_steps > 0:
                # ... (日誌記錄邏輯不變) ...
                if rewards_since_last_log: avg_reward = np.mean(rewards_since_last_log)
                else: avg_reward = avg_rewards_for_plot[-1] if avg_rewards_for_plot else 0.0
                plot_step_points.append(total_steps); avg_rewards_for_plot.append(avg_reward)
                rewards_since_last_log = []
                print(f"Run: {exp_name} | Steps: {total_steps}/{MAX_TOTAL_STEPS} | Episodes: {episode_count} | "
                      f"Avg Rew (last interval): {avg_reward:.2f} | EPS: {agent.current_epsilon:.4f}")
                # plot_avg_reward(plot_step_points, avg_rewards_for_plot, exp_name) # 可選，關閉以加速

            if done:
                break
    
        rewards_since_last_log.append(episode_reward)
    
    model_save_path = f"ddqn_models/{exp_name}_final_{total_steps}_steps.pth"
    agent.save_model(model_save_path)
    print(f"--- Experiment {exp_name} finished at {total_steps} steps. ---")
    plt.ioff()
    return plot_step_points, avg_rewards_for_plot

# =========================================================
# <<< REPLACED: 主程式區塊，現在呼叫 Curiosity 實驗 >>>
# =========================================================
if __name__ == "__main__":
    # --- 實驗設定 (從 testwrapperdiff1.py 中沿用) ---
    EXPERIMENT_NAME = "Freeway_Curiosity_DDQN" # <<< MODIFIED: 新的實驗名稱
    NUM_RUNS = 4
    
    # --- VAE 模型路徑 (與 testwrapperdiff1.py 相同) ---
    VAE_MODEL_PATH = "checkpoints_vae_improved/model_epoch_495_-1.pth" 

    # --- 超參數 (與 testwrapperdiff1.py 完全相同) ---
    REAL_BUFFER_CAPACITY = 20000
    VIRTUAL_BUFFER_CAPACITY = 20000
    BATCH_SIZE_REAL = 64
    BATCH_SIZE_VIRTUAL = 32
    LEARNING_RATE_REAL = 0.0001
    LEARNING_RATE_VIRTUAL = 0.00003

    # <<< NEW: 從 CURIOSITY.py 移植過來的好奇心超參數 >>>
    BETA_INTRINSIC = 0.1 # 控制內在獎勵權重的關鍵參數

    # --- 執行實驗 ---
    if not os.path.exists(VAE_MODEL_PATH):
        print(f"錯誤：找不到 VAE 模型檔案於 {VAE_MODEL_PATH}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        world_model = WorldModel(VAE_MODEL_PATH, device)
        
        all_runs_rewards = []
        all_runs_steps = []
        safe_exp_name = sanitize_filename(EXPERIMENT_NAME)
    
        for i in range(NUM_RUNS):
            print(f"\n{'='*15} Starting Run {i + 1}/{NUM_RUNS} {'='*15}")
            run_name = f"Run_{i + 1}"
            
            # <<< MODIFIED: 呼叫新的實驗函式 >>>
            step_points, scores_for_one_run = run_curiosity_experiment(
                run_name, 
                world_model
            )
            all_runs_steps.append(step_points)
            all_runs_rewards.append(scores_for_one_run)
        
        # ... (後續的數據對齊、儲存、繪圖邏輯完全不變) ...
        print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
        max_steps = max(steps[-1] for steps in all_runs_steps if steps) if all_runs_steps else 0
        LOG_EVERY_STEPS = 2000 # 確保此處的值與函式內的值一致
        if max_steps > LOG_EVERY_STEPS:
            common_steps_axis = np.arange(LOG_EVERY_STEPS, max_steps + 1, LOG_EVERY_STEPS)
            aligned_rewards = []
            for i in range(NUM_RUNS):
                if all_runs_steps[i] and all_runs_rewards[i]:
                     aligned_rewards.append(np.interp(common_steps_axis, all_runs_steps[i], all_runs_rewards[i]))
            if aligned_rewards:
                aligned_rewards_np = np.array(aligned_rewards)
                mean_rewards = np.mean(aligned_rewards_np, axis=0)
                std_rewards = np.std(aligned_rewards_np, axis=0)
                output_dir, file_basename = save_experiment_results(common_steps_axis, mean_rewards, std_rewards, filename_prefix=safe_exp_name)
                # ... (繪圖邏輯) ...
        else:
            print("沒有足夠的數據來生成最終圖表。")
        
        print("全部流程完成！")