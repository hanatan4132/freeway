import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import os
import torchvision.utils as vutils



### <<< NEW: 具有更高容量和跳躍連接的改進版 CVAE >>> ###
import torch
import torch.nn as nn

class ConditionalVAE_Lite(nn.Module):
    """
    改進版 'Lite' CVAE，使用 one-hot 編碼的動作作為條件。
    """
    # <<< MODIFIED: 將 action_dim 替換為 num_actions >>>
    def __init__(self, latent_dim=128, num_actions=3, in_channels=2, out_channels=1):
        super(ConditionalVAE_Lite, self).__init__()
        self.latent_dim = latent_dim
        self.num_actions = num_actions # 儲存動作數量

        # --- Encoder (保持不變) ---
        self.enc_conv1 = nn.Sequential(nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU())
        self.enc_conv2 = nn.Sequential(nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU())
        self.enc_conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU())
        self.enc_conv4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU())
        
        self.flattened_size = 256 * 6 * 6
        self.fc_mu = nn.Linear(self.flattened_size, latent_dim)
        self.fc_log_var = nn.Linear(self.flattened_size, latent_dim)

        # --- Decoder ---
        # <<< MODIFIED: 更新全連接層的輸入維度以包含 one-hot 動作向量 >>>
        self.decoder_fc = nn.Linear(latent_dim + num_actions, self.flattened_size)
        
        # 轉置卷積層 (保持不變)
        self.dec_deconv1 = nn.Sequential(nn.ConvTranspose2d(256, 128, 3, 2, 1, 1), nn.ReLU()) 
        self.dec_deconv2 = nn.Sequential(nn.ConvTranspose2d(128 + 128, 64, 3, 2, 1, 0), nn.ReLU()) 
        self.dec_deconv3 = nn.Sequential(nn.ConvTranspose2d(64 + 64, 32, 4, 2, 1), nn.ReLU())   
        self.dec_deconv4 = nn.Sequential(nn.ConvTranspose2d(32 + 32, out_channels, 4, 2, 1), nn.Sigmoid()) 

        # --- 獎勵預測器 ---
        # <<< MODIFIED: 更新全連接層的輸入維度 >>>
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim + num_actions, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def encode(self, x):
        # ... (此方法保持不變) ...
        skip1 = self.enc_conv1(x)
        skip2 = self.enc_conv2(skip1)
        skip3 = self.enc_conv3(skip2)
        skip4 = self.enc_conv4(skip3)
        h = skip4.view(skip4.size(0), -1)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var, skip1, skip2, skip3, skip4

    def reparameterize(self, mu, log_var):
        # ... (此方法保持不變) ...
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, action, skips):
        # ... (此方法保持不變, torch.cat 會自動處理維度) ...
        skip1, skip2, skip3, skip4 = skips
        z_action = torch.cat([z, action], dim=1)
        h = self.decoder_fc(z_action)
        h = h.view(h.size(0), 256, 6, 6)
        h = self.dec_deconv1(h)[:, :, :11, :11]
        h = torch.cat([h, skip3], dim=1)
        h = self.dec_deconv2(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec_deconv3(h)
        h = torch.cat([h, skip1], dim=1)
        predicted_screen = self.dec_deconv4(h)
        predicted_reward = self.reward_predictor(z_action)
        return predicted_screen, predicted_reward

    def forward(self, screen_stack, action):
        # ... (此方法保持不變) ...
        mu, log_var, skip1, skip2, skip3, skip4 = self.encode(screen_stack)
        z = self.reparameterize(mu, log_var)
        skips = (skip1, skip2, skip3, skip4)
        predicted_screen, predicted_reward = self.decode(z, action, skips)
        return predicted_screen, predicted_reward, mu, log_var

# --- 2. GameDataset (無需修改) ---
class GameDataset(Dataset):
    def __init__(self, npz_path, num_actions=3): # <<< MODIFIED: 增加 num_actions 參數
        data = np.load(npz_path)
        self.s_t = data['s_t']
        self.s_t_plus_1 = data['s_t_plus_1']
        self.s_t_plus_2 = data['s_t_plus_2']
        self.a_t = data['a_t']
        self.r_t_plus_1 = data['r_t_plus_1']
        
        self.num_actions = num_actions # 儲存動作數量

        print(f"Dataset loaded. Number of samples: {len(self.a_t)}")
        unique, counts = np.unique(self.r_t_plus_1, return_counts=True)
        print("Reward distribution in dataset:", dict(zip(unique, counts)))

    def __len__(self):
        return len(self.a_t)

    def process_frame(self, frame):
        # 假設 frame 已經是 [0,1] 的 float32
        tensor = torch.from_numpy(frame).unsqueeze(0).float() 
        return tensor

    def __getitem__(self, idx):
        s_t_proc = self.process_frame(self.s_t[idx])
        s_t_plus_1_proc = self.process_frame(self.s_t_plus_1[idx])
        input_stack = torch.cat([s_t_proc, s_t_plus_1_proc], dim=0)
        
        target_frame = self.process_frame(self.s_t_plus_2[idx])
        
        # --- 【核心修改】 ---
        # 1. 獲取整數動作
        action_int = self.a_t[idx]
        # 2. 將整數動作轉換為 one-hot 張量
        action = F.one_hot(torch.tensor(action_int, dtype=torch.long), num_classes=self.num_actions).float()
        
        reward = torch.tensor([self.r_t_plus_1[idx]], dtype=torch.float32)
        return input_stack, action, reward, target_frame


### <<< MODIFIED: 損失函數增加 loss_type 選項 >>> ###
def vae_loss_function(pred_screen, true_screen, pred_reward, true_reward, mu, log_var, beta, loss_type='bce'):
    # 根據選項選擇重建損失
    if loss_type.lower() == 'mse':
        screen_loss = F.mse_loss(pred_screen, true_screen, reduction='sum')
    else: # 預設為 BCE
        screen_loss = F.binary_cross_entropy(pred_screen, true_screen, reduction='sum')
    
    reward_loss = F.mse_loss(pred_reward, true_reward, reduction='sum')
    kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    total_loss = screen_loss + reward_loss + beta * kld_loss
    return total_loss, screen_loss, reward_loss, kld_loss


# --- 4. 可視化函式 (無需修改) ---
def save_reconstruction_comparison(model, device, vis_batch, epoch, save_dir):
    model.eval()
    with torch.no_grad():
        input_frames, action, _, target_frames = vis_batch
        input_frames, action, target_frames = input_frames.to(device), action.to(device), target_frames.to(device)
        pred_frames, _, _, _ = model(input_frames, action)
        
        # 將輸入的前景幀也加入比較
        input_foreground = input_frames[:, 1:2, :, :].cpu() # 取 input_stack 的第二幀 s_t+1
        target_frames, pred_frames = target_frames.cpu(), pred_frames.cpu()
        
        comparison_list = []
        for i in range(target_frames.size(0)):
            comparison_list.append(input_foreground[i])
            comparison_list.append(target_frames[i])
            comparison_list.append(pred_frames[i])
            
        # 每 3 張為一組 (輸入, 真實, 預測)
        comparison = torch.stack(comparison_list)
        save_path = os.path.join(save_dir, f"reconstruction_epoch_{epoch+1}.png")
        vutils.save_image(comparison, save_path, nrow=3 * 4) # 每行顯示4組比較


# --- 5. 訓練函式 (修改以傳遞 loss_type) ---
def train(model, train_loader, val_loader, optimizer, device, epochs, beta, loss_type,
          save_interval, model_save_dir, best_model_path, 
          vis_batch, vis_dir, start_epoch=0, best_val_loss=float('inf')):
    
    for epoch in range(start_epoch, epochs):
        model.train()
        train_loss_sum, train_screen_loss_sum, train_kld_loss_sum = 0, 0, 0
        for batch_idx, (input_frames, action, reward, target_frames) in enumerate(train_loader):
            input_frames, action, reward, target_frames = (d.to(device) for d in [input_frames, action, reward, target_frames])
            optimizer.zero_grad()
            
            pred_frames, pred_reward, mu, log_var = model(input_frames, action)
            
            loss, screen_loss, _, kld_loss = vae_loss_function(pred_frames, target_frames, pred_reward, reward, mu, log_var, beta, loss_type)
            
            batch_loss = loss / len(input_frames)
            batch_loss.backward()
            optimizer.step()
            
            train_loss_sum += batch_loss.item()
            train_screen_loss_sum += (screen_loss / len(input_frames)).item()
            train_kld_loss_sum += (kld_loss / len(input_frames)).item()

        avg_train_loss = train_loss_sum / len(train_loader)
        avg_screen_loss = train_screen_loss_sum / len(train_loader)
        avg_kld_loss = train_kld_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            for input_frames, action, reward, target_frames in val_loader:
                input_frames, action, reward, target_frames = (d.to(device) for d in [input_frames, action, reward, target_frames])
                pred_frames, pred_reward, mu, log_var = model(input_frames, action)
                loss, _, _, _ = vae_loss_function(pred_frames, target_frames, pred_reward, reward, mu, log_var, beta, loss_type)
                val_loss_sum += (loss / len(input_frames)).item()
        
        avg_val_loss = val_loss_sum / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.2f} (Screen: {avg_screen_loss:.2f}, KLD: {avg_kld_loss:.2f}) | Val Loss: {avg_val_loss:.2f}")

        # 儲存邏輯保持不變
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, best_model_path)
            print(f"  -> New best model saved with Val Loss: {avg_val_loss:.4f}")

        if (epoch + 1) % save_interval == 0:
            periodic_path = os.path.join(model_save_dir, f"model_{epoch+1}_{avg_val_loss:.4f}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
            }, periodic_path)
        
        save_reconstruction_comparison(model, device, vis_batch, epoch, vis_dir)


# --- 主執行區塊 ---
if __name__ == '__main__':
    # --- 超參數與路徑設定 ---
    DATA_PATH = "reward_shaped.npz"
    MODEL_SAVE_DIR = "checkpoints_vae_onehot" # <<< MODIFIED: 建議使用新的目錄
    VISUALIZATION_DIR = "visualizations_vae_onehot" # <<< MODIFIED
    
    ### <<< MODIFIED: 增加模型和損失類型選項 >>> ###
    # 'original' 或 'improved'
    MODEL_TYPE = 'improved' 
    # 'bce' 或 'mse'
    LOSS_TYPE = 'mse'      
    NUM_ACTIONS = 3 
    ### <<< MODIFIED: 調整超參數建議值 >>> ###
    LATENT_DIM = 128        # 建議增加到 64 或 128
    ACTION_DIM = 1
    LEARNING_RATE = 0.0002 # 可以稍微調整學習率
    BATCH_SIZE = 128
    EPOCHS = 500
    BETA = 0.8            # 建議從 1.0 開始，如果重建效果仍不佳可嘗試 0.8
    SAVE_INTERVAL = 15
    VAL_SPLIT = 0.1

    # 繼續訓練的設定
    RESUME_TRAINING = False # 首次訓練請設為 False
    BEST_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, f"best_one-hot.pth")
    LOAD_MODEL_PATH = BEST_MODEL_PATH 

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(VISUALIZATION_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Configuration ---")
    print(f"Device: {device}")
    print(f"Model Type: {MODEL_TYPE}")
    print(f"Loss Type: {LOSS_TYPE}")
    print(f"Latent Dim: {LATENT_DIM}")
    print(f"Beta: {BETA}")
    print(f"---------------------")

    if not os.path.exists(DATA_PATH):
        print(f"錯誤: 在 '{DATA_PATH}' 找不到資料檔案。")
    else:
        # 資料載入
        full_dataset = GameDataset(npz_path=DATA_PATH, num_actions=NUM_ACTIONS)
        val_size = int(len(full_dataset) * VAL_SPLIT)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0, pin_memory=True)
        vis_batch = next(iter(val_loader))

        # --- <<< MODIFIED: 根據 MODEL_TYPE 初始化模型 >>> ---
        if MODEL_TYPE == 'improved':
            model = ConditionalVAE_Lite(latent_dim=LATENT_DIM, num_actions=NUM_ACTIONS, in_channels=2, out_channels=1).to(device)

        
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        start_epoch = 0
        best_val_loss = float('inf')

        # 載入 checkpoint 的邏輯 (保持不變)
        if RESUME_TRAINING and os.path.exists(LOAD_MODEL_PATH):
            print(f"Resuming training from checkpoint: {LOAD_MODEL_PATH}")
            checkpoint = torch.load(LOAD_MODEL_PATH, map_location=device)
            try:
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch']
                best_val_loss = checkpoint.get('best_val_loss', float('inf'))
                print(f"Resumed from epoch {start_epoch} with best validation loss {best_val_loss:.4f}")
            except (KeyError, TypeError):
                print("Checkpoint format is old. Loading model state_dict only.")
                model.load_state_dict(checkpoint)
        else:
            print("Starting training from scratch.")

        train(model, train_loader, val_loader, optimizer, device, EPOCHS, BETA, LOSS_TYPE,
              SAVE_INTERVAL, MODEL_SAVE_DIR, BEST_MODEL_PATH,
              vis_batch, VISUALIZATION_DIR,
              start_epoch=start_epoch, best_val_loss=best_val_loss)