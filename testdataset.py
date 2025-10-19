import numpy as np
import matplotlib.pyplot as plt
import os
import random

# --- 設定 ---
# 資料集檔案的路徑
DATASET_PATH = "reward_shaped.npz"
# 要隨機抽取並顯示的樣本數量
NUM_SAMPLES_TO_SHOW = 5

def inspect_dataset(path, num_samples):
    """
    載入 .npz 資料集，並隨機繪製指定數量的樣本以進行視覺化檢查。
    """
    # 1. 檢查檔案是否存在
    if not os.path.exists(path):
        print(f"錯誤：找不到資料集檔案 '{path}'")
        print("請確認檔案名稱是否正確，以及是否與此腳本放在同一個資料夾中。")
        return

    # 2. 載入資料
    try:
        data = np.load(path)
    except Exception as e:
        print(f"載入檔案時發生錯誤: {e}")
        return

    # 3. 顯示資料集基本資訊
    print("--- 資料集資訊 ---")
    print(f"檔案路徑: {path}")
    print("包含的資料鍵 (Keys):", list(data.files))
    
    # 檢查是否包含必要的鍵
    required_keys = ['s_t', 's_t_plus_1', 's_t_plus_2', 'a_t', 'r_t_plus_1']
    if not all(key in data.files for key in required_keys):
        print("\n錯誤：資料集缺少必要的鍵。請檢查您的資料收集程式。")
        print(f"應包含: {required_keys}")
        return
        
    num_total_samples = len(data['a_t'])
    print(f"總樣本數: {num_total_samples}")
    print(f"s_t 影像形狀: {data['s_t'].shape}")
    print("-" * 20 + "\n")

    if num_total_samples == 0:
        print("資料集中沒有樣本，無法進行繪圖。")
        return
        
    # 4. 隨機選取索引
    # 從所有可能的索引中，隨機選取 N 個不重複的索引
    indices_to_show = random.sample(range(num_total_samples), min(num_samples, num_total_samples))
    print(f"將顯示索引為 {indices_to_show} 的 {len(indices_to_show)} 個隨機樣本...")

    # 5. 迴圈繪製每個選中的樣本
    for i, idx in enumerate(indices_to_show):
        # 從資料集中提取對應索引的資料
        s_t = data['s_t'][idx]
        s_t_plus_1 = data['s_t_plus_1'][idx]
        s_t_plus_2 = data['s_t_plus_2'][idx]
        action = data['a_t'][idx]
        reward = data['r_t_plus_1'][idx]

        # 建立一個 1x3 的子圖來並排顯示三張影像
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        # 設定整個圖表的大標題，顯示動作和獎勵
        fig.suptitle(
            f"樣本 #{i+1} (原始索引: {idx})\n"
            f"動作 (a_t): {action} | 獎勵 (r_t+1): {reward:.4f}",
            fontsize=16
        )

        # 繪製 s_t
        axes[0].imshow(s_t, cmap='gray')
        axes[0].set_title("State (s_t)")
        axes[0].axis('off') # 隱藏座標軸

        # 繪製 s_t_plus_1
        axes[1].imshow(s_t_plus_1, cmap='gray')
        axes[1].set_title("State (s_t+1)")
        axes[1].axis('off')

        # 繪製 s_t_plus_2
        axes[2].imshow(s_t_plus_2, cmap='gray')
        axes[2].set_title("Next State (s_t+2)")
        axes[2].axis('off')

        plt.tight_layout(rect=[0, 0.03, 1, 0.90]) # 調整佈局以容納大標題
        plt.show()

if __name__ == "__main__":
    inspect_dataset(DATASET_PATH, NUM_SAMPLES_TO_SHOW)