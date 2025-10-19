import json
import numpy as np

# 載入 EET_PER 資料
with open("experiment_results_dynaddqn/Freeway_Curiosity_DDQN_20251007_234319.json", "r") as f:
    data = json.load(f)

means = np.array(data["mean"], dtype=float)

# 滑動平均視窗大小 (可調整，例如 10、20、50)
window = 5
smooth_means = np.convolve(means, np.ones(window)/window, mode="valid")

# 補齊開頭長度（讓輸出長度與原始一致）
pad_len = len(means) - len(smooth_means)
smooth_means = np.concatenate([np.full(pad_len, smooth_means[0]), smooth_means])

# 更新 JSON
data["mean"] = smooth_means.tolist()

# 儲存結果
with open("experiment_results_dynaddqn/Freeway_Curiosity_DDQN_smoothed.json", "w") as f:
    json.dump(data, f, indent=4)

print("已輸出平滑化版本：Freeway_EET_PER_DDQN_smoothed.json")