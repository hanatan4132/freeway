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
import re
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

def evaluate_model(cvae_model, dqn_model, env, rollout_depth=4, device='cuda'):
    """
    使用給定的 CVAE 和 DQN 模型，在環境中運行一個回合，並計算預測損失。

    Returns:
        float: 該回合的平均 rollout 損失。
    """
    total_rollout_loss = 0.0
    num_steps = 0
    
    state, info = env.reset()
    done = False

    # 運行一個內部回合（直到得分或被撞）
    while not done:
        # 1. DQN 選擇動作
        state_np = np.array(state, dtype=np.float32)
        with torch.no_grad():
            state_tensor = torch.from_numpy(state_np).unsqueeze(0).to(device)
            q_values = dqn_model(state_tensor)
        action = q_values.max(1)[1].item()

        # 2. 在真實環境中執行一步，以獲取「真實的未來」
        next_state, real_reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # 3. 使用 CVAE 進行多步預測 (rollout)
        with torch.no_grad():
            # 準備 CVAE 的初始輸入
            cvae_input_np = state_np[-2:]
            rollout_input_tensor = torch.from_numpy(cvae_input_np).unsqueeze(0).to(device)
            
            # 準備 DQN 用於 rollout 內部動作選擇的 state
            rollout_state_np = state_np
            
            step_rollout_loss = 0.0

            for i in range(rollout_depth):
                # a) 在當前的 rollout 狀態下，用 DQN 選擇一個動作
                rollout_state_tensor = torch.from_numpy(rollout_state_np).unsqueeze(0).to(device)
                rollout_q_values = dqn_model(rollout_state_tensor)
                rollout_action = rollout_q_values.max(1)[1].item()
                
                # b) 將動作轉換為 one-hot
                action_int_tensor = torch.tensor([rollout_action], dtype=torch.long, device=device)
                action_tensor = F.one_hot(action_int_tensor, num_classes=env.action_space.n).float()

                # c) 使用 CVAE 預測下一幀和獎勵
                predicted_frame_tensor, predicted_reward_tensor, _, _ = cvae_model(rollout_input_tensor, action_tensor)
                
                # d) 獲取「真實的」下一幀以進行比較
                # 我們需要一個臨時的環境副本來模擬真實的未來
                # 為了簡化，我們先只比較第一步的預測
                if i == 0:
                    real_next_frame_np = np.array(next_state)[-1]
                    real_next_reward = real_reward

                    # 計算第一步的幀和獎勵損失 (MSE)
                    frame_loss = F.mse_loss(predicted_frame_tensor.squeeze(), torch.from_numpy(real_next_frame_np).to(device))
                    reward_loss = F.mse_loss(predicted_reward_tensor.squeeze(), torch.tensor(real_next_reward, device=device).float())
                    step_rollout_loss += frame_loss.item() + reward_loss.item()

                # e) 更新下一次 rollout 的輸入
                last_frame_of_input = rollout_input_tensor[:, 1:, :, :]
                rollout_input_tensor = torch.cat([last_frame_of_input, predicted_frame_tensor], dim=1)
                
                # 更新 rollout 的 state (用預測的幀來替換)
                rollout_state_np = np.roll(rollout_state_np, -1, axis=0)
                rollout_state_np[-1] = predicted_frame_tensor.squeeze().cpu().numpy()

        total_rollout_loss += step_rollout_loss
        num_steps += 1
        state = next_state
        
        if num_steps > 1000: # 防止無限迴圈
            print("Warning: Episode exceeded 1000 steps, breaking.")
            break

    # 返回這個回合的平均每步損失
    return total_rollout_loss / num_steps if num_steps > 0 else float('inf')


if __name__ == "__main__":
    # --- 參數設定 ---
    CVAE_CHECKPOINTS_DIR = "checkpoints_vae_onehot"
    DQN_MODEL_PATH = "ddqn_models/mode1diff1.pth"
    ROLLOUT_DEPTH = 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. 建立一個用於評估的、無渲染的環境 ---
    # 【重要】我們只需要 CleanResetFrameWrapper 來定義回合，不需要 VirtualEpisodeWrapper
    env = gym.make("ALE/Freeway-v5", frameskip=1) # 無需 render_mode
    env = CleanResetFrameWrapper(env)
    env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
    env = FrameStackObservation(env, 4)
    
    num_actions = env.action_space.n
    state_shape = (4, 84, 84)

    # --- 2. 載入預訓練的 DQN Agent (用於在環境中導航) ---
    dqn_model = CNN_DQN(state_shape, num_actions=num_actions).to(device)
    if not os.path.exists(DQN_MODEL_PATH):
        raise FileNotFoundError(f"DQN model not found at: {DQN_MODEL_PATH}")
    dqn_model.load_state_dict(torch.load(DQN_MODEL_PATH, map_location=device))
    dqn_model.eval()
    print(f"Successfully loaded DQN model: {DQN_MODEL_PATH}")

    # --- 3. 遍歷、載入和評估所有 CVAE 模型 ---
    results = []
    
    # 獲取所有模型檔案
    model_files = [f for f in os.listdir(CVAE_CHECKPOINTS_DIR) if f.startswith('model_epoch_') and f.endswith('.pth')]
    
    # 從檔案名稱中提取 epoch 數字並進行排序 (從大到小)
    def get_epoch_from_filename(filename):
        match = re.search(r'model_epoch_(\d+)', filename)
        return int(match.group(1)) if match else -1
        
    sorted_model_files = sorted(model_files, key=get_epoch_from_filename, reverse=True)

    for filename in sorted_model_files:
        epoch = get_epoch_from_filename(filename)
        
        # 只測試您指定的範圍
        if epoch > 495 or epoch < 270:
            continue
            
        model_path = os.path.join(CVAE_CHECKPOINTS_DIR, filename)
        
        print(f"\n--- Evaluating model: {filename} ---")
        
        # 載入當前的 CVAE 模型
        cvae_model = ConditionalVAE_Lite(latent_dim=128, num_actions=num_actions).to(device)
        checkpoint = torch.load(model_path, map_location=device)
        try:
            cvae_model.load_state_dict(checkpoint['model_state_dict'])
        except (KeyError, TypeError):
            cvae_model.load_state_dict(checkpoint)
        cvae_model.eval()

        # 執行評估
        avg_loss = evaluate_model(cvae_model, dqn_model, env, rollout_depth=ROLLOUT_DEPTH, device=device)
        
        print(f"Model {filename} | Average Loss: {avg_loss:.6f}")
        results.append((filename, avg_loss))

    # --- 4. 排序並打印結果 ---
    if results:
        # 根據 loss (元組的第二個元素) 進行排序 (從小到大)
        sorted_results = sorted(results, key=lambda item: item[1])
        
        print("\n\n--- Top 3 CVAE Models with the Lowest Loss ---")
        for i, (filename, loss) in enumerate(sorted_results[:3]):
            print(f"  #{i+1}: {filename} (Loss: {loss:.6f})")
    else:
        print("\nNo models were evaluated.")

    env.close()
    print("\nEvaluation finished.")