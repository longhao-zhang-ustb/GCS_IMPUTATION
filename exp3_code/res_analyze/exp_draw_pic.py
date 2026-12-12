import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from tqdm import tqdm
import krippendorff as krippendorff

# 字体设置为Times New Roman
plt.rcParams['font.sans-serif'] = ['Times New Roman']
# cmap = LinearSegmentedColormap.from_list('cold_warm', ["#2633e4", "#13ce5a", "#fa9b3c", '#d7191c'])
cmap = LinearSegmentedColormap.from_list('cold_warm', ["#2633e4", "#13ce5a", "#fa9b3c"])

def calc_krippendorff_alpha_with_ci(data_matrix, n_boot=1000, seed=42, alpha_level=0.05):
    """
    计算 Krippendorff's Alpha (ordinal) 及其 Bootstrap 95% CI
    
    参数:
        data_matrix: numpy array, 形状应为 (评分者/方法数, 患者数)。
                     如果你的数据是 (患者数, 方法数)，请在传入前转置。
        n_boot: Bootstrap 抽样次数
        seed: 随机种子，保证可复现
        alpha_level: 显著性水平，默认 0.05 (即 95% CI)
    
    返回:
        alpha_point: 点估计值
        lower: 置信区间下限
        upper: 置信区间上限
    """
    # 安全检查：只有1种值直接返回NaN
    unique_values = np.unique(data_matrix[~np.isnan(data_matrix)])
    if len(unique_values) <= 1:
        # 如果全是一个值（或者全是NaN），说明所有方法给出的分数完全相同，没有分歧
        print(f"警告: 该亚组只有一种评分值 {unique_values}，无法计算 Alpha，返回 NaN。")
        return np.nan, np.nan, np.nan
    
    # 1. 计算无抽样的点估计值
    alpha_point = krippendorff.alpha(
        reliability_data=data_matrix, 
        level_of_measurement="ordinal"
    )
    
    n_patients = data_matrix.shape[1] # 获取患者总数（列数）
    boot_alphas = []
    
    np.random.seed(seed)
    
    # 2. Bootstrap 循环
    for _ in tqdm(range(n_boot), desc="Bootstrap 计算 Alpha", unit="次", leave=False):
        # 有放回地随机抽样患者的列索引
        indices = np.random.choice(n_patients, n_patients, replace=True)
        
        # 构造抽样后的矩阵：所有方法都抽取这批患者
        sample_matrix = data_matrix[:, indices]
        
        try:
            # 计算该次抽样的 Alpha
            a = krippendorff.alpha(
                reliability_data=sample_matrix, 
                level_of_measurement="ordinal"
            )
            # 过滤掉 NaN 值（虽然极罕见，但某些极端抽样可能导致分母为0）
            if not np.isnan(a):
                boot_alphas.append(a)
        except Exception:
            # 极少数情况下，Bootstrap 可能抽到全是一个值的样本导致无法计算，直接跳过
            pass

    # 3. 计算置信区间
    lower = np.percentile(boot_alphas, (alpha_level / 2) * 100)
    upper = np.percentile(boot_alphas, (1 - alpha_level / 2) * 100)
    
    return alpha_point, lower, upper
def draw_scatter(df, col_name, n_class=5):
    
    if n_class == 5:
        cmap = LinearSegmentedColormap.from_list('cold_warm', ["#2633e4", "#13ce5a", "#fa9b3c", '#d7191c'])
    elif n_class == 4:
        cmap = LinearSegmentedColormap.from_list('cold_warm', ["#2633e4", "#13ce5a", "#fa9b3c"])
    
    df_full = df[['open_one\'s_eyes', 'motion', col_name]]
    rng = np.random.default_rng(42)
    jitter = 0.08
    
    x = df_full['motion'] + rng.normal(0, jitter, len(df_full))
    y = df_full["open_one's_eyes"] + rng.normal(0, jitter, len(df_full))
    
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        x=x, y=y,
        hue=df_full[col_name].astype(int),
        palette=cmap, s=10, alpha=0.9
    )
    plt.xlabel('Motor score', fontsize=18, fontweight='bold')
    plt.ylabel("Eyes score", fontsize=18, fontweight='bold')
    plt.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.12),
        ncol=len(df_full[col_name].unique()),   
        frameon=False,
        markerscale=3, 
        fontsize=18
    )
    plt.gca().tick_params(labelsize=18)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout()
    # plt.show()
    # 保存图片
    plt.savefig(r'exp3_code\\fig\\20261116_dt_record_18plus_' + col_name + r'.tif', dpi=300)
    # plt.show()
    plt.close()

if __name__ == '__main__':
    full_file = r'exp3_code\\data\\20261116_dt_record_18plus_5_not_miss_del_impute.csv'
    many_method_file_impute = r'exp3_code\\data\\20261116_dt_record_18plus_5_miss_del_paper_methods.csv'
    similar_impute = r'exp3_code\\data\\20261116_dt_record_18plus_5_miss_del_similar.csv'
    df_mm = pd.read_csv(many_method_file_impute)
    df_similar = pd.read_csv(similar_impute)
    df_full = pd.read_csv(full_file)
    
    y_rc = df_mm['language_rutledge_ceil'].values.tolist()
    y_rf = df_mm['language_rutledge_floor'].values.tolist()
    y_rr = df_mm['language_rutledge_round'].values.tolist()
    y_pa = df_mm['language_paul'].values.tolist()
    y_mc = df_mm['language_meredith_ceil'].values.tolist()
    y_mf = df_mm['language_meredith_floor'].values.tolist()
    y_mr = df_mm['language_meredith_round'].values.tolist()
    y_ps = df_similar['language_similar'].values.tolist()
    
    res = np.array([y_rc, y_rf, y_rr, y_pa, y_mc, y_mf, y_mr, y_ps])
    
    # alpha_point, lower, upper = calc_krippendorff_alpha_with_ci(res, n_boot=1000, seed=42)
    # print(f"resrippendorff's Alpha: {alpha_point:.3f} (95% CI: {lower:.3f}–{upper:.3f})")

    # 读取df_full的open_one's_eyes, motion, language列
    col_name = 'language' # df_full
    draw_scatter(df_full, col_name)
    
    col_name = 'language_rutledge_round' # df_mm
    draw_scatter(df_mm, col_name)
    col_name = 'language_rutledge_floor' # df_mm
    draw_scatter(df_mm, col_name, n_class=4)
    col_name = 'language_rutledge_ceil' # df_mm
    draw_scatter(df_mm, col_name)
    col_name = 'language_paul' # df_mm
    draw_scatter(df_mm, col_name)
    col_name = 'language_meredith_round' # df_mm
    draw_scatter(df_mm, col_name)
    col_name = 'language_meredith_floor' # df_mm
    draw_scatter(df_mm, col_name, n_class=4)
    col_name = 'language_meredith_ceil' # df_mm
    draw_scatter(df_mm, col_name)
    
    col_name = 'language_similar' # df_similar
    draw_scatter(df_similar, col_name)    