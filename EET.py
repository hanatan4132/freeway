import gymnasium as gym
import numpy as np
from collections import deque
import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
import os
import re
import json
import time
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py

# --- CNN_DQN (保持不變) ---
class CNN_DQN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CNN_DQN, self).__init__()
        self.input_channels = input_shape[0]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.input_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU()
        )
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            conv_output_size = self.conv_layers(dummy_input).view(1, -1).size(1)
            
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 512), nn.ReLU(),
            nn.Linear(512, num_actions)
        )
        print(f"DQN Input Shape: {input_shape}, Actions: {num_actions}")

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x).view(x.size(0), -1))

# --- Wrappers (從您的 Freeway 腳本中複製過來，保持不變) ---
class CleanResetFrameWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        next_obs_to_return = obs
        if reward > 0:
            terminated = True
            next_obs_to_return = self.last_obs 
            info['goal_reached'] = True
        self.last_obs = obs
        return next_obs_to_return, reward, terminated, truncated, info

class VirtualEpisodeWrapper(gym.Wrapper):
    def __init__(self, env, max_steps):
        super().__init__(env)
        self.max_steps = max_steps
        self.current_steps_in_virtual_episode = 0
        self.internal_reset_needed = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.current_steps_in_virtual_episode = 0
        self.internal_reset_needed = False
        return obs, info

    def step(self, action):
        if self.internal_reset_needed:
            self.env.reset()
            self.internal_reset_needed = False
            
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.current_steps_in_virtual_episode += 1
        is_virtual_episode_over = self.current_steps_in_virtual_episode >= self.max_steps
        
        if terminated:
            self.internal_reset_needed = True

        return obs, reward, False, is_virtual_episode_over, info

class FreewayLaneRewardWrapper(gym.Wrapper):
    def __init__(self, env,
                 lane_y = [6, 20, 37, 53, 70, 84, 102, 117, 134, 149, 165],
                 lane_reward=5,
                 goal_reward_multiplier=50,
                 collision_penalty=-1.0, 
                 player_y_ram_addr=14,
                 debug=False): # <<< MODIFIED: 將 debug 預設為 False
        super().__init__(env)
        self.lane_y = lane_y[:]
        self.lane_reward = lane_reward
        self.goal_reward_multiplier = goal_reward_multiplier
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

        if info.get('goal_reached', False):
            bonus = original_reward * self.goal_reward_multiplier
            shaped_reward += bonus
            if self.debug:
                print(f"\n[GOAL DETECTED] Original reward {original_reward}, bonus {bonus} added.")
        else:
            y_change = current_y - self.previous_y if self.previous_y is not None else 0
            start_y = self.lane_y[0]
            
            if (self.previous_y is not None) and (current_y <= start_y + 1) and ((self.previous_y - current_y) > 5):
                shaped_reward += self.collision_penalty
                if self.debug:
                    print(f"\n[COLLISION DETECTED] Y dropped from {self.previous_y} to {current_y}. Penalty {self.collision_penalty} applied.")
            else:
                if y_change > 0:
                    for i, y in enumerate(self.lane_y):
                        if (self.previous_y < y) and (current_y >= y) and (i not in self.visited_lanes):
                            shaped_reward += self.lane_reward
                            self.visited_lanes.add(i)
                            if self.debug:
                                print(f"\n[LANE CROSSED] Passed lane {i} (Y={y}). +{self.lane_reward} reward.")

        self.previous_y = current_y
        return obs, shaped_reward, terminated, truncated, info

# =========================================================
# <<< REPLACED: 使用 EET.py 中的 PrioritizedReplayBuffer >>>
# =========================================================
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta=0.4):
        self.capacity = capacity
        self.buffer = []
        self.priorities = []
        self.alpha = alpha
        self.beta = beta
        self.position = 0

    def push(self, transition, td_error, bellman_error, w1, w2):
        priority = (w1 * abs(td_error) + w2 * abs(bellman_error) + 1e-6)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = transition
            self.priorities[self.position] = priority
            self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        scaled_priorities = np.array(self.priorities) ** self.alpha
        probs = scaled_priorities / np.sum(scaled_priorities)
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[i] for i in indices]
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        return samples, indices, torch.tensor(weights, dtype=torch.float32)

    def update_priorities(self, indices, td_errors, bellman_errors, w1, w2):
        for i, td, be in zip(indices, td_errors, bellman_errors):
            self.priorities[i] = w1 * abs(td) + w2 * abs(be) + 1e-6

    def __len__(self):
        return len(self.buffer)


# ====================================================================
# <<< MODIFIED: 將 DDQN Agent 改造為使用 EET (Error Expectation Trade-off) >>>
# ====================================================================
class DDQNAgent:
    def __init__(self, env, state_shape, 
                 buffer_capacity, batch_size,
                 gamma, eps_start, eps_end, eps_decay, lr,
                 alpha=0.6, beta=0.4, w1=0.2, w2=0.8, eet_update_interval=10):
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Agent using device: {self.device}")
        
        self.state_shape = state_shape
        self.num_actions = env.action_space.n
        
        self.policy_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net = CNN_DQN(self.state_shape, self.num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        
        self.replay_buffer = PrioritizedReplayBuffer(buffer_capacity, alpha, beta)
        
        self.batch_size = batch_size
        
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        
        # <<< NEW: EET 相關參數 >>>
        self.w1 = w1
        self.w2 = w2
        self.eet_update_interval = eet_update_interval

    @property
    def current_epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               math.exp(-1. * self.steps_done / self.eps_decay)

    def select_action(self, state):
        self.steps_done += 1
        if random.random() > self.current_epsilon:
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(self.device)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
        else:
            return self.env.action_space.sample()

    def store_experience(self, state_np, action, reward, next_state_np, done):
        # <<< MODIFIED: 計算 TD 誤差和 Bellman 誤差以設定 EET 優先級 >>>
        state_tensor = torch.from_numpy(state_np).unsqueeze(0).float().to(self.device)
        next_state_tensor = torch.from_numpy(next_state_np).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            q_sa = self.policy_net(state_tensor)[0, action].item()
            
            # TD 誤差計算 (DDQN)
            next_actions_for_target = self.policy_net(next_state_tensor).argmax(dim=1, keepdim=True)
            next_q_value = self.target_net(next_state_tensor).gather(1, next_actions_for_target).item()
            td_target = reward + (1 - done) * self.gamma * next_q_value
            td_error = td_target - q_sa

            # Bellman 誤差計算 (EET 特有，假設均勻隨機策略)
            q_values_next_state_policy = self.policy_net(next_state_tensor).squeeze()
            uniform_probs = torch.ones(self.num_actions, device=self.device) / self.num_actions
            bellman_expect = (q_values_next_state_policy * uniform_probs).sum().item()
            bellman_error = reward + self.gamma * bellman_expect - q_sa

        transition = (state_np, action, reward, next_state_np, done)
        self.replay_buffer.push(transition, td_error, bellman_error, self.w1, self.w2)
        
    def train(self):
        if len(self.replay_buffer) < self.batch_size: return
        
        batch_transitions, indices, weights = self.replay_buffer.sample(self.batch_size)
        
        states_np, actions, rewards, next_states_np, dones = zip(*batch_transitions)

        states = torch.from_numpy(np.array(states_np)).float().to(self.device)
        next_states = torch.from_numpy(np.array(next_states_np)).float().to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)
        weights = weights.unsqueeze(1).to(self.device)

        q_values = self.policy_net(states).gather(1, actions)
        
        with torch.no_grad():
            next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
            next_q_values = self.target_net(next_states).gather(1, next_actions)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        td_error_batch = target_q_values - q_values
        
        loss = (weights * td_error_batch.pow(2)).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # <<< MODIFIED: 訓練後更新 EET 優先級 >>>
        with torch.no_grad():
            q_values_next_state_policy_batch = self.policy_net(next_states)
            uniform_probs_batch = torch.ones_like(q_values_next_state_policy_batch).to(self.device) / self.num_actions
            bellman_expect_batch = (q_values_next_state_policy_batch * uniform_probs_batch).sum(dim=1, keepdim=True)
            bellman_errors_batch = (rewards + self.gamma * bellman_expect_batch - q_values).squeeze().tolist()
        
        self.replay_buffer.update_priorities(indices, td_error_batch.detach().squeeze().tolist(), bellman_errors_batch, self.w1, self.w2)

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(self.policy_net.state_dict(), filepath)
        print(f"✅ DDQN model saved to {filepath}")

    # <<< NEW: 從 EET.py 移植過來的權重更新函式 >>>
    def update_eet_weights(self, zeta=1.2, lr=0.003):
        ratio = self.w1 / (self.w2 + 1e-8)
        dw1 = (zeta - ratio) * (-2 / (self.w1 + self.w2 + 1e-8) ** 2)
        dw2 = -dw1
        self.w1 = max(0.0, self.w1 - lr * dw1)
        self.w2 = max(0.0, self.w2 - lr * dw2)
        total = self.w1 + self.w2
        self.w1 /= total
        self.w2 /= total

# --- 輔助函式 (保持不變) ---
def sanitize_filename(name): return re.sub(r'[\\/*?:"<>|]', "_", name)


def save_experiment_results(steps_axis, mean_scores, std_scores, filename_prefix="experiment"):
    result = {
        "steps": steps_axis.tolist(),
        "mean": mean_scores.tolist(),
        "std": std_scores.tolist()
    }
    output_dir = "experiment_results_standard_per_ddqn" # <<< MODIFIED: 新的輸出目錄
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"{output_dir}/{filename_prefix}_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(result, f, indent=2)
    print(f"✅ 實驗結果已儲存至: {filename}")
    return output_dir, f"{filename_prefix}_{timestamp}"

def plot_avg_reward(step_points, avg_rewards_list, exp_name):
    plt.figure(1, figsize=(10, 5)); plt.clf()
    plt.title(f"Training... ({exp_name})")
    plt.xlabel("Total Steps")
    plt.ylabel("Average Reward (of episodes since last plot)")
    plt.plot(step_points, avg_rewards_list, marker='o', linestyle='-')
    plt.grid(True)
    plt.show(block=False); plt.pause(0.1)



# =============================================================
# <<< MODIFIED: 核心實驗函式，現在運行 EET-PER-DDQN >>>
# =============================================================
def run_eet_per_ddqn_experiment(exp_name):
    print(f"--- Starting Experiment: {exp_name} ---")
    plt.ion()

    # --- Freeway 環境參數 (保持不變) ---
    MAX_TOTAL_STEPS = 720000
    VIRTUAL_EPISODE_STEPS = 2000
    LOG_EVERY_STEPS = 2000 # 保持與 PER 數據的記錄頻率一致
    
    FRAME_STACK_SIZE = 4
    STATE_SHAPE = (FRAME_STACK_SIZE, 84, 84)
    GAMMA = 0.99
    EPS_START = 1.0; EPS_END = 0.05; EPS_DECAY = 75000
    TARGET_UPDATE_FREQ = 2000
    LEARNING_STARTS = 10000
    TRAIN_EVERY = 4

    # <<< NEW: EET 相關超參數 >>>
    PER_ALPHA = 0.6
    PER_BETA = 0.4
    PER_W1_INIT = 0.2
    PER_W2_INIT = 0.8
    PER_EET_UPDATE_INTERVAL = 10 # 每 10 個虛擬回合更新一次權重

    # --- 環境建立與 Wrapper 套用 (保持不變) ---
    env = gym.make("ALE/Freeway-v5", render_mode="rgb_array", frameskip=1, mode=1, difficulty=1)
    env = CleanResetFrameWrapper(env)
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
    env = FreewayLaneRewardWrapper(env, debug=False)
    env = VirtualEpisodeWrapper(env, max_steps=VIRTUAL_EPISODE_STEPS)
    env = FrameStackObservation(env, 4)

    # Agent 的建立 (使用 EET 參數)
    agent = DDQNAgent(
        env, state_shape=STATE_SHAPE,
        buffer_capacity=BUFFER_CAPACITY, batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        gamma=GAMMA, eps_start=EPS_START, eps_end=EPS_END, eps_decay=EPS_DECAY,
        alpha=PER_ALPHA, beta=PER_BETA,
        w1=PER_W1_INIT, w2=PER_W2_INIT,
        eet_update_interval=PER_EET_UPDATE_INTERVAL
    )
    
    plot_step_points = []
    avg_rewards_for_plot = []
    rewards_since_last_log = []
    
    total_steps = 0
    episode_count = 0
    
    while total_steps < MAX_TOTAL_STEPS:
        state, info = env.reset()
        episode_reward = 0
        done = False
        episode_count += 1

        while not done:
            action = agent.select_action(np.array(state, dtype=np.float32)) # <<< MODIFIED: 確保傳入 numpy array
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated 

            agent.store_experience(np.array(state, dtype=np.float32), action, reward, np.array(next_state, dtype=np.float32), done)

            if total_steps >= LEARNING_STARTS and total_steps % TRAIN_EVERY == 0:
                agent.train()
            
            state = next_state
            episode_reward += reward
            total_steps += 1
    
            if total_steps >= LEARNING_STARTS and total_steps % TARGET_UPDATE_FREQ == 0 :
                agent.update_target_network()

            if total_steps % LOG_EVERY_STEPS == 0 and total_steps > 0:
                if rewards_since_last_log:
                    avg_reward = np.mean(rewards_since_last_log)
                else:
                    avg_reward = avg_rewards_for_plot[-1] if avg_rewards_for_plot else 0.0

                plot_step_points.append(total_steps)
                avg_rewards_for_plot.append(avg_reward)
                rewards_since_last_log = []
                
                print(f"Run: {exp_name} | Steps: {total_steps}/{MAX_TOTAL_STEPS} | Episodes: {episode_count} | "
                      f"Avg Rew: {avg_reward:.2f} | EPS: {agent.current_epsilon:.4f} | "
                      f"w1: {agent.w1:.4f}, w2: {agent.w2:.4f}") # <<< MODIFIED: 打印 w1, w2
                
                plot_avg_reward(plot_step_points, avg_rewards_for_plot, exp_name)

            if done:
                break
        
        rewards_since_last_log.append(episode_reward)
        
        # <<< NEW: 在每個虛擬回合結束後，更新 EET 權重 >>>
        if episode_count % agent.eet_update_interval == 0:
            agent.update_eet_weights()

    model_save_path = f"ddqn_models/{exp_name}_final_{total_steps}_steps.pth"
    agent.save_model(model_save_path)
    print(f"--- Experiment {exp_name} finished at {total_steps} steps. ---")
    plt.ioff()
    return plot_step_points, avg_rewards_for_plot


# --- 主程式：執行多次 EET-PER-DDQN 實驗 ---
if __name__ == "__main__":
    EXPERIMENT_NAME = "Freeway_EET_PER_DDQN" # <<< MODIFIED: 新的實驗名稱
    NUM_RUNS = 4
    
    # --- 超參數 (與之前的 per.py 保持一致) ---
    BUFFER_CAPACITY = 20000
    BATCH_SIZE = 64
    LEARNING_RATE = 0.0001

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    all_runs_rewards = []
    all_runs_steps = []
    safe_exp_name = sanitize_filename(EXPERIMENT_NAME)

    for i in range(NUM_RUNS):
        print(f"\n{'='*15} Starting Run {i + 1}/{NUM_RUNS} {'='*15}")
        run_name = f"Run_{i + 1}"
        
        step_points, scores_for_one_run = run_eet_per_ddqn_experiment(run_name)
        
        all_runs_steps.append(step_points)
        all_runs_rewards.append(scores_for_one_run)
    
    print(f"\n{'='*20} 所有 {NUM_RUNS} 次實驗運行完畢，正在處理結果... {'='*20}")
    
    
    max_steps = max(steps[-1] for steps in all_runs_steps if steps)
    LOG_EVERY_STEPS = 2000 # 確保此處的值與 run_per_ddqn_experiment 函式內的值一致
    common_steps_axis = np.arange(LOG_EVERY_STEPS, max_steps + 1, LOG_EVERY_STEPS)

    aligned_rewards = []
    for i in range(NUM_RUNS):
        if all_runs_steps[i] and all_runs_rewards[i]:
             aligned_rewards.append(np.interp(common_steps_axis, all_runs_steps[i], all_runs_rewards[i]))
    
    aligned_rewards_np = np.array(aligned_rewards)
    mean_rewards = np.mean(aligned_rewards_np, axis=0)
    std_rewards = np.std(aligned_rewards_np, axis=0)
    
    output_dir, file_basename = save_experiment_results(
        common_steps_axis, mean_rewards, std_rewards, filename_prefix=safe_exp_name
    )
    
    plt.figure(figsize=(12, 7))
    plt.plot(common_steps_axis, mean_rewards, label=f'Mean Reward (over {NUM_RUNS} runs)', color='blue') # <<< MODIFIED: 顏色區分
    plt.fill_between(common_steps_axis, mean_rewards - std_rewards, mean_rewards + std_rewards, 
                     color='blue', alpha=0.2, label='±1 Std Dev') # <<< MODIFIED: 顏色區分
    
    plt.title(f"Standard PER-DDQN Performance on Freeway\n({EXPERIMENT_NAME})") # <<< MODIFIED: 新標題
    plt.xlabel("Total Steps")
    plt.ylabel(f"Average Reward") 
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    plot_filename = f"{output_dir}/{file_basename}_plot.png"
    plt.savefig(plot_filename)
    print(f"✅ 最終平均結果圖已儲存至: {plot_filename}")
    
    # plt.show() # 在無 GUI 環境下關閉此行
    print("全部流程完成！")