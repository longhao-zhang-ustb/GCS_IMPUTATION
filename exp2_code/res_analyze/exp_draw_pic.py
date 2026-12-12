import pandas as pd
from scipy.stats import wilcoxon
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

# 设置英文字体（如果论文需要）
plt.rcParams['font.sans-serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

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
    
    # ================= 1. 计算Wilcoxon统计量 =================
    # 注意：Wilcoxon检验在样本量极大且数据高度集中时，可能会产生大量警告（如zero_method），这在临床数据中正常
    print("--- Wilcoxon signed-rank test vs Patient Similarity ---")
    try:
        print("Rutledge round:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_round, zero_method='zsplit'))
        print("Rutledge ceil:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_ceil, zero_method='zsplit'))
        print("Rutledge floor:", wilcoxon(y_pred_all_similar, y_pred_all_rutledge_floor, zero_method='zsplit'))
        print("Paul:", wilcoxon(y_pred_all_similar, y_pred_all_paul, zero_method='zsplit'))
        print("Meredith round:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_round, zero_method='zsplit'))
        print("Meredith ceil:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_ceil, zero_method='zsplit'))
        print("Meredith floor:", wilcoxon(y_pred_all_similar, y_pred_all_meredith_floor, zero_method='zsplit'))
    except Exception as e:
        print("Wilcoxon test warning/error:", e)

    # ================= 2. 准备绘图数据 =================
    methods_data = {
        'True value': y_true_all,
        'RC': y_pred_all_rutledge_ceil,
        'RF': y_pred_all_rutledge_floor,
        'RR': y_pred_all_rutledge_round,
        'MC': y_pred_all_meredith_ceil,
        'MF': y_pred_all_meredith_floor,
        'MR': y_pred_all_meredith_round,
        'SI': y_pred_all_paul,
        'PS': y_pred_all_similar,
    }
    
    # 统计各方法在 1-5 分的比例
    scores = [1, 2, 3, 4, 5]
    plot_data = {}

    for name, preds in methods_data.items():
        counts = pd.Series(preds).value_counts(normalize=True).reindex(scores, fill_value=0)
        plot_data[name] = (counts.values * 100).tolist() # 转换为百分比

    # 获取真实值的分布基准
    true_dist = plot_data['True value']
    methods_list = [m for m in plot_data.keys() if m != 'True value']

    # ================= 3. 绘制分面哑铃图 =================
    # 创建一个 1行5列 的画布，共享 Y 轴
    fig, axes = plt.subplots(1, 5, figsize=(18, 6), sharey=True)
    
    # 配色方案
    true_color = '#000000'      
    pred_color = "#2D2BD8"      
    
    y_positions = np.arange(len(methods_list))

    for i, score in enumerate(scores):
        ax = axes[i]
        true_pct = true_dist[i]
        
        # 1. 画连接线 (Dumbbell 的杆)
        for j, method in enumerate(methods_list):
            pred_pct = plot_data[method][i]
            ax.plot([true_pct, pred_pct], [j, j], color='grey', linestyle='-', linewidth=2, alpha=0.4, zorder=1)
        
        # 2. 画真实值基准线 (贯穿整个子图的黑虚线)
        ax.axvline(true_pct, color=true_color, linestyle='--', linewidth=1.5, alpha=0.7, zorder=2)
        
        # 3. 画预测值的点
        pred_pcts = [plot_data[m][i] for m in methods_list]
        ax.scatter(pred_pcts, y_positions, color=pred_color, s=80, edgecolor='white', linewidth=1.5, zorder=10)
        
        ax.set_title(f'Verbal score = {score}', fontsize=15, pad=10)
        ax.set_xlabel('Proportion (%)', fontsize=15)
        ax.tick_params(axis='both', which='major', labelsize=15) 
        ax.set_xlim(-2, 100)
        
        # 隐藏右侧和上方的边框
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_zorder(1)
        
    # 设置最左侧子图的 Y 轴标签
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(methods_list, fontsize=13)
    # 翻转 Y 轴，让第一个方法排在最上面
    axes[0].invert_yaxis()

    # ================= 4. 全局图例与布局 =================
    # 自定义图例
    legend_elements = [
        mlines.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='True distribution'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor=pred_color, markersize=8, label='Estimated distribution'),
        mlines.Line2D([0], [0], color='grey', lw=2, alpha=0.4, label='Deviation')
    ]
    
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.05), 
               ncol=3, frameon=False, fontsize=15)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88, bottom=0.15) # 给主标题和图例留出空间
    
    # 保存图片
    # plt.show()
    plt.savefig(r'exp2_code\\figs\\exp2_01_20261109_dumbbell.tif', dpi=300, bbox_inches='tight')