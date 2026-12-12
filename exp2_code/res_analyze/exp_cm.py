import pandas as pd
from scipy.stats import wilcoxon
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from sklearn.metrics import confusion_matrix
import seaborn as sns
from scipy import stats

# 设置英文字体（如果论文需要）
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

def calc_rbc_effect_size(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    
    diff = x - y
    non_zero_mask = diff != 0
    n = int(np.sum(non_zero_mask))
    
    if n == 0:
        return 0.0
        
    x_nz = x[non_zero_mask]
    y_nz = y[non_zero_mask]
    
    abs_diff = np.abs(x_nz - y_nz)
    ranks = stats.rankdata(abs_diff)
    
    W_plus = np.sum(ranks[(x_nz - y_nz) > 0])
    # 用 float 计算，防止溢出
    total_rank_sum = float(n * (n + 1) / 2)
    W_minus = total_rank_sum - W_plus
    
    return (W_plus - W_minus) / total_rank_sum

if __name__ == '__main__':
    
    folds = [0, 1, 2, 3, 4]
    y_true_all = []
    y_pred_all_rutledge_round = []
    y_pred_all_rutledge_ceil = []
    y_pred_all_rutledge_floor = []
    y_pred_all_paul = []
    y_pred_all_meredith_round = []
    y_pred_all_meredith_ceil = []
    y_pred_all_meredith_floor = []
    y_pred_all_similar = []
    
    for fold in folds:
        base_file = r'exp2_code\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '_impute.csv'
        similar_file = r'exp2_code\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '_similar.csv'
        df_eval = pd.read_csv(base_file)
        df_similar = pd.read_csv(similar_file)
        
        # 读取真实标签列
        true_labels = df_eval['language'].values.tolist()
        y_true_all.extend(true_labels)
        
        y_pred_all_rutledge_round.extend(df_eval['language_rutledge_round'].values.tolist())
        y_pred_all_rutledge_ceil.extend(df_eval['language_rutledge_ceil'].values.tolist())
        y_pred_all_rutledge_floor.extend(df_eval['language_rutledge_floor'].values.tolist())
        y_pred_all_paul.extend(df_eval['language_paul'].values.tolist())
        y_pred_all_meredith_round.extend(df_eval['language_meredith_round'].values.tolist())
        y_pred_all_meredith_ceil.extend(df_eval['language_meredith_ceil'].values.tolist())
        y_pred_all_meredith_floor.extend(df_eval['language_meredith_floor'].values.tolist())
        y_pred_all_similar.extend(df_similar['language_similar'].values.tolist())
    
    # # ================= 1. 计算Wilcoxon统计量 =================
    # # 注意：Wilcoxon检验在样本量极大且数据高度集中时，可能会产生大量警告（如zero_method），这在临床数据中正常
    # print("--- Wilcoxon signed-rank test vs Patient Similarity ---")
    # try:
    #     print("Rutledge round:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_round, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_rutledge_round))
    #     print("Rutledge ceil:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_ceil, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_rutledge_ceil))
    #     print("Rutledge floor:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_floor, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_rutledge_floor))
    #     print("Paul:", wilcoxon(y_pred_all_similar, y_pred_all_paul, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_paul))
    #     print("Meredith round:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_round, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_meredith_round))
    #     print("Meredith ceil:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_ceil, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_meredith_ceil))
    #     print("Meredith floor:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_floor, zero_method='zsplit'), calc_rbc_effect_size(y_pred_all_similar, y_pred_all_meredith_floor))
    # except Exception as e:
    #     print("Wilcoxon test warning/error:", e)

    # ================= 2. 准备绘图数据 =================
    methods_data = {
        'Rutledge ceil': y_pred_all_rutledge_ceil,
        'Rutledge floor': y_pred_all_rutledge_floor,
        'Rutledge round': y_pred_all_rutledge_round,
        'Meredith ceil': y_pred_all_meredith_ceil,
        'Meredith floor': y_pred_all_meredith_floor,
        'Meredith round': y_pred_all_meredith_round,
        'Paul': y_pred_all_paul,
        'Patient similarity': y_pred_all_similar,
    }
    
    # 创建 2 行 4 列的画布
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten() # 将 2x4 的二维数组展平，方便用 for 循环遍历
    
    # 固定 x 和 y 轴的标签
    labels = [1, 2, 3, 4, 5]
    
    for idx, (method_name, preds) in enumerate(methods_data.items()):
        ax = axes[idx]
        
        # 计算混淆矩阵 (行是真实值，列是预测值)
        cm = confusion_matrix(y_true_all, preds, labels=labels)
        
        # 画热力图
        sns.heatmap(
            cm, 
            annot=True,         # 显示格子里的数字
            fmt='d',            # 数字格式为整数
            cmap='YlGnBu',       # 颜色映射(蓝色系，越深代表人数越多)
            cbar=False,         # 子图中不需要单独的颜色条，以节省空间
            ax=ax,
            xticklabels=labels,
            yticklabels=labels,
            linewidths = 0.5,
            annot_kws={"size": 16, "fontweight": "bold"} # 数字字体大小和加粗
        )
        
        for text in ax.texts:
            val = int(text.get_text())
            text.set_text(f"{val:,}")
        
        # 美化子图
        ax.set_title(method_name, fontsize=16, pad=10)
        ax.set_xlabel('Estimated verbal score', fontweight='bold', fontsize=16)
        ax.set_ylabel('Observed verbal score', fontweight='bold', fontsize=16)
        
        # 设置刻度字体大小
        ax.tick_params(axis='both', which='major', labelsize=16)
    
    # 调整布局，防止子图重叠
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(r'exp2_code\\figs\\exp2_02_confusion_matrices.tif', dpi=300, bbox_inches='tight')
    # plt.show()