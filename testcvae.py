import gymnasium as gym
import numpy as np
from collections import deque
import matplotlib.pyplot as plt
import torch
import os
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py
from traincvae import ConditionalVAE
# --- <<< MODIFIED: 同時匯入兩個 CVAE 模型類 >>> ---
from CVAE_onehot import  ConditionalVAE_Lite 
from trainDDQN import CNN_DQN
import torch.nn.functional as F
# --- 可視化函式 (無需修改) ---
def plot_rollout_comparison(s_t, s_t_plus_1, actual_next_frame, imagined_frames,
                            action, actual_reward, imagined_rewards, step):
    rollout_depth = len(imagined_frames)
    num_plots = 3 + rollout_depth
    
    fig, axes = plt.subplots(1, num_plots, figsize=(num_plots * 3, 4))
    
    imagined_reward_sum = sum(imagined_rewards)
    title = (f"Step: {step} | Action: {action}\n"
             f"Actual Reward (1-step): {actual_reward:.3f} | Imagined Reward Sum ({rollout_depth}-steps): {imagined_reward_sum:.3f}")
    fig.suptitle(title, fontsize=16)

    axes[0].imshow(s_t, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Input (t)")
    axes[0].axis('off')

    axes[1].imshow(s_t_plus_1, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title("Input (t+1)")
    axes[1].axis('off')

    axes[2].imshow(actual_next_frame, cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("REAL Frame (t+2)")
    axes[2].axis('off')

    for i in range(rollout_depth):
        frame = imagined_frames[i]
        reward = imagined_rewards[i]
        axes[3 + i].imshow(frame, cmap='gray', vmin=0, vmax=1)
        axes[3 + i].set_title(f"IMAGINED (t+{3+i})\nR: {reward:.2f}")
        axes[3 + i].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.pause(0.01) # 使用 pause 替代 show，避免阻塞
    plt.close(fig) # 顯示後立即關閉，防止視窗堆積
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

if __name__ == "__main__":
    # --- <<< MODIFIED: 增加模型類型和損失函數的配置 >>> ---
    # 請確保這些設定與您要測試的已訓練模型檔案相匹配
    CVAE_MODEL_TYPE = 'improved'  # 'original' 或 'improved'
    CVAE_LOSS_TYPE = 'mse'        # 'bce' 或 'mse'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 動態生成模型檔案名稱和路徑
    CVAE_CHECKPOINTS_DIR = "checkpoints_vae_onehot"
    CVAE_MODEL_NAME = f"model_epoch_405_-1.pth"
    CVAE_MODEL_PATH = os.path.join(CVAE_CHECKPOINTS_DIR, CVAE_MODEL_NAME)
    
    DQN_MODEL_PATH = "ddqn_models/mode1diff1.pth"
    
    # 根據模型類型設定正確的潛在維度
    LATENT_DIM = 128  # 與訓練時使用的 latent_dim 保持一致
    NUM_TEST_EPISODES = 25
    ROLLOUT_DEPTH = 3
    MAX_TOTAL_STEPS = 1000000       # 外部訓練總步數
    VIRTUAL_EPISODE_STEPS = 2000
    plt.ion() # 開啟互動模式

    # --- 環境設定 (無需修改) ---
    env = gym.make("ALE/Freeway-v5", render_mode="rgb_array", frameskip=1, mode=1, difficulty=1)

    # 2. 數據淨化 Wrapper (靠內)
    # 這個 Wrapper 確保每次得分後，內部回合結束，並回傳乾淨的幀
    env = CleanResetFrameWrapper(env)
    
    # 3. 畫面預處理與動作重複
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)

    # 4. 虛擬回合 Wrapper (靠外)
    # 這個 Wrapper 將多個內部回合拼接成一個長的、固定時長的訓練回合
    env = VirtualEpisodeWrapper(env, max_steps=VIRTUAL_EPISODE_STEPS)

    # 5. 幀堆疊 (最外)
    env = FrameStackObservation(env, 4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- <<< MODIFIED: 根據 CVAE_MODEL_TYPE 條件式地初始化模型 >>> ---
    print(f"Attempting to load CVAE model type: '{CVAE_MODEL_TYPE}'")

    cvae_model = ConditionalVAE_Lite(latent_dim=LATENT_DIM, num_actions=3).to(device)

        
    # DQN 模型初始化 (無需修改)
    state_shape=(4, 84, 84)
    dqn_model = CNN_DQN(state_shape, num_actions=env.action_space.n).to(device)

    # --- 模型載入 (兼容性載入邏輯無需修改) ---
    # CVAE
    if not os.path.exists(CVAE_MODEL_PATH):
        raise FileNotFoundError(f"CVAE model not found at: {CVAE_MODEL_PATH}")
    checkpoint_cvae = torch.load(CVAE_MODEL_PATH, map_location=device)
    try:
        cvae_model.load_state_dict(checkpoint_cvae['model_state_dict'])
    except (KeyError, TypeError):
        cvae_model.load_state_dict(checkpoint_cvae)
    cvae_model.eval()
    print(f"Successfully loaded CVAE model: {CVAE_MODEL_PATH}")

    # DQN
    if not os.path.exists(DQN_MODEL_PATH):
        raise FileNotFoundError(f"DQN model not found at: {DQN_MODEL_PATH}")
    checkpoint_dqn = torch.load(DQN_MODEL_PATH, map_location=device)
    try:
        dqn_model.load_state_dict(checkpoint_dqn['model_state_dict'])
    except (KeyError, TypeError):
        dqn_model.load_state_dict(checkpoint_dqn)
    dqn_model.eval()
    print(f"Successfully loaded DQN model: {DQN_MODEL_PATH}")

    # --- 主測試迴圈 (核心邏輯無需修改) ---
    for i_episode in range(NUM_TEST_EPISODES):
        print(f"\n--- Episode {i_episode+1}/{NUM_TEST_EPISODES} ---")
        state, info = env.reset()
        done = False
        step_count = 0
        plot = False
        while not done:
            env.render()
            
            # 1. DQN 選擇動作
            state_np = np.array(state)
            state_tensor = torch.from_numpy(state_np).unsqueeze(0).to(device)
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).unsqueeze(0).float().to(device)
                q_values = dqn_model(state_tensor)
                
            action = q_values.max(1)[1].item()
            action_int_tensor = torch.tensor([action], dtype=torch.long).to(device)
            # 2. 使用 F.one_hot 進行轉換
            action_tensor = F.one_hot(action_int_tensor, num_classes=3).float()

            # 2. CVAE 連續向前預測 N 步 (此部分邏輯完全兼容新舊模型)
            
            
            
            imagined_frames = []
            imagined_rewards = []
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state_np = np.array(next_state)
            next_state_np = np.array(next_state)
            '''s_t_actual = next_state_np[-3]
            s_t1_actual = next_state_np[-2]
            s_t2_actual = next_state_np[-1]
            if plot:
                plot_rollout_comparison(
                    s_t_actual, s_t1_actual, 
                    s_t2_actual, imagined_frames,
                    action, reward, imagined_rewards, step_count
                )
                #plot = False'''
            cvae_input_np = next_state_np[-2:] # 取最新的兩幀
            rollout_input_tensor = torch.from_numpy(cvae_input_np).unsqueeze(0).to(device)
            #if  reward > 0:
            #print(reward)
            done = terminated or truncated
            for i in range(ROLLOUT_DEPTH):
                with torch.no_grad():
                    
                    action = env.action_space.sample()
                    action_int_tensor = torch.tensor([action], dtype=torch.long).to(device)
                    # 2. 使用 F.one_hot 進行轉換
                    action_tensor = F.one_hot(action_int_tensor, num_classes=3).float()
                    predicted_frame_tensor, predicted_reward_tensor, _, _ = cvae_model(rollout_input_tensor, action_tensor)
                
                imagined_frame_np = predicted_frame_tensor.squeeze().cpu().numpy()
                imagined_reward = predicted_reward_tensor.item()
                imagined_frames.append(imagined_frame_np)
                imagined_rewards.append(imagined_reward)
                #if  imagined_reward > 7:
                #print(imagined_reward)
                plot = True
                last_frame_of_input = rollout_input_tensor[:, 1:, :, :]
                rollout_input_tensor = torch.cat([last_frame_of_input, predicted_frame_tensor], dim=1)

            # 3. 在真實環境中執行一步
            
            #if reward != 0:
            #print(reward)
            # 4. 可視化比較
            next_state_np = np.array(next_state)
            s_t_actual = next_state_np[-3]
            s_t1_actual = next_state_np[-2]
            s_t2_actual = next_state_np[-1]
            if plot:
                plot_rollout_comparison(
                    s_t_actual, s_t1_actual, 
                    s_t2_actual, imagined_frames,
                    action, reward, imagined_rewards, step_count
                )
                #plot = False
            if  reward > 0:
                next_state, reward, terminated, truncated, info = env.step(0)
                next_state, reward, terminated, truncated, info = env.step(0)
                next_state, reward, terminated, truncated, info = env.step(0)
            state = next_state
            step_count += 1
            if step_count > 5000:
                break

    env.close()
    plt.ioff()
    plt.close('all')

    print("\nTest finished.")