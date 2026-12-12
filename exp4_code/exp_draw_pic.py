import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import wilcoxon
from tqdm import tqdm
import krippendorff

# 设置字体Times New Roman
plt.rcParams['font.sans-serif'] = ['Times New Roman']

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

def bootstrap_agreement_ci(y1, y2, n_boot=1000, alpha=0.05):
    """
    计算两种方法完全一致率的 Bootstrap 95% CI
    返回：CI 宽度 (上限 - 下限)
    """
    n = len(y1)
    if n == 0:
        return 0.0
    
    # 如果两者完全相同，CI 宽度直接为 0
    if np.array_equal(y1, y2):
        return 0.0

    boot_rates = []
    np.random.seed(42)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        rate = np.mean(y1[idx] == y2[idx])
        boot_rates.append(rate)
    
    lower = np.percentile(boot_rates, (alpha / 2) * 100)
    upper = np.percentile(boot_rates, (1 - alpha / 2) * 100)
    return upper - lower


def plot_network_with_ci_linestyle(sub_matrix, method_names, file_path, 
                                   agree_threshold=0.50, 
                                   label_threshold=0.65, 
                                   ci_width_threshold=0.15):
    """
    绘制带 CI 线形提示的网络图
    """
    n_methods = len(method_names)
    agree_matrix = np.zeros((n_methods, n_methods))
    p_matrix = np.ones((n_methods, n_methods))
    ci_width_matrix = np.zeros((n_methods, n_methods))

    print("正在计算两两方法的一致率、P 值和 95% CI 宽度...")
    for i in tqdm(range(n_methods), desc="计算指标"):
        for j in range(i, n_methods):
            if i == j:
                agree_matrix[i, j] = 1.0
                p_matrix[i, j] = 0.0
                ci_width_matrix[i, j] = 0.0
            else:
                # 1. 一致率
                agree_matrix[i, j] = np.mean(sub_matrix[:, i] == sub_matrix[:, j])
                agree_matrix[j, i] = agree_matrix[i, j]
                
                # 2. Wilcoxon P 值
                try:
                    _, p_val = wilcoxon(sub_matrix[:, i], sub_matrix[:, j], zero_method="zsplit")
                except:
                    p_val = 1.0
                p_matrix[i, j] = p_val
                p_matrix[j, i] = p_val
                
                # 3. Bootstrap CI 宽度
                ci_w = bootstrap_agreement_ci(sub_matrix[:, i], sub_matrix[:, j])
                ci_width_matrix[i, j] = ci_w
                ci_width_matrix[j, i] = ci_w

    df_agree = pd.DataFrame(agree_matrix, index=method_names, columns=method_names)
    df_pval = pd.DataFrame(p_matrix, index=method_names, columns=method_names)

    # ================= 开始绘图 =================
    fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
    G = nx.Graph()
    G.add_nodes_from(method_names)
    
    # 分类存储边
    edges_solid_red = []
    edges_dashed_red = []
    edges_solid_blue = []
    edges_dashed_blue = []
    
    edge_weights = {}
    edge_labels = {}
    
    for i in range(n_methods):
        for j in range(i+1, n_methods):
            agree = df_agree.iloc[i, j]
            p_val = df_pval.iloc[i, j]
            ci_w = ci_width_matrix[i, j]
            
            # 只有一致率大于阈值才画线
            if agree >= agree_threshold:
                u, v = method_names[i], method_names[j]
                G.add_edge(u, v)
                edge_weights[(u, v)] = agree
                
                # 判断线形：CI 宽度大于阈值画虚线，否则画实线
                is_wide_ci = ci_w > ci_width_threshold
                
                # 判断颜色：P 值
                if p_val < 0.05:
                    if is_wide_ci:
                        edges_dashed_red.append((u, v))
                    else:
                        edges_solid_red.append((u, v))
                else:
                    if is_wide_ci:
                        edges_dashed_blue.append((u, v))
                    else:
                        edges_solid_blue.append((u, v))
                
                # 只有一致率高且显著时才标数字
                if agree >= label_threshold:
                    edge_labels[(u, v)] = f"{agree:.3f}"

    pos = nx.circular_layout(G, scale=1.0)
    
    # 画节点
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color='white', edgecolors='#333333', 
                           node_size=4000, linewidths=2)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color='#333333', 
                            font_size=18, font_weight='bold')

    # 线条粗细映射
    def get_width(u, v):
        w = edge_weights.get((u, v), 1.0)
        return 1.0 + (w - agree_threshold) * 15

    # 分别绘制 4 类边
    if edges_solid_red:
        nx.draw_networkx_edges(G, pos, edgelist=edges_solid_red, ax=ax,
                               width=[get_width(u, v) for u, v in edges_solid_red],
                               edge_color="#E65614", style='solid', alpha=0.9)
    if edges_dashed_red:
        nx.draw_networkx_edges(G, pos, edgelist=edges_dashed_red, ax=ax,
                               width=[get_width(u, v) for u, v in edges_dashed_red],
                               edge_color='#E65614', style='dashed', alpha=0.9)
    if edges_solid_blue:
        nx.draw_networkx_edges(G, pos, edgelist=edges_solid_blue, ax=ax,
                               width=[get_width(u, v) for u, v in edges_solid_blue],
                               edge_color="#0A34BE", style='solid', alpha=0.9)
    if edges_dashed_blue:
        nx.draw_networkx_edges(G, pos, edgelist=edges_dashed_blue, ax=ax,
                               width=[get_width(u, v) for u, v in edges_dashed_blue],
                               edge_color='#0A34BE', style='dashed', alpha=0.9)

    # 画边上的数值标签
    if edge_labels:
        for (u, v), label in edge_labels.items():
            if u < v:
                pos_ratio = 0.35  # 偏向前一个节点
            else:
                pos_ratio = 0.65  # 偏向后一个节点
                
            nx.draw_networkx_edge_labels(
                G, pos, 
                edge_labels={(u, v): label}, 
                ax=ax, font_size=16, 
                font_weight='bold', font_color='black',
                bbox=dict(
                    boxstyle="round,pad=0.05", # pad=0.05 确保白框只比文字大一点点
                    facecolor="white",        # 白色背景
                    edgecolor="none",         # 去掉边框线
                    alpha=0.9                 
                ),
                label_pos=pos_ratio  # 动态位置
            )

    # 图例配置
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#E65614", lw=3, label='p-value < 0.05 (Significant)'),
        Line2D([0], [0], color="#0A34BE", lw=3, label='p-value ≥ 0.05 (Not significant)')
    ]
    
    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0), 
              ncol=2, frameon=False, fontsize=18)
    
    ax.axis('off')
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    plt.tight_layout()
    plt.savefig(file_path, dpi=300)
    # plt.show()

if __name__ == '__main__':
    many_method_file_impute = r'exp3_code\\data\\20261105_dt_record_18plus_5_miss_del_many_methods.csv'
    similar_impute = r'exp3_code\\data\\20261105_dt_record_18plus_5_miss_del_similar.csv'
    icd_file = r'exp_data\\20261109_patient_icd.csv'
    df_mm = pd.read_csv(many_method_file_impute)
    df_similar = pd.read_csv(similar_impute)
    df_icd = pd.read_csv(icd_file)
    
    method_names = ['RC', 'RF', 'RR', 'PA', 'MC', 'MF', 'MR', 'PS']
    
    ##########################################################################
    # 筛选Age大于等于60的记录
    df_mm_old = df_mm[df_mm['Age'] >= 60]
    df_similar_old = df_similar[df_similar['Age'] >= 60]
    
    rc = df_mm_old['language_rutledge_ceil'].values.tolist()
    rf = df_mm_old['language_rutledge_floor'].values.tolist()
    rr = df_mm_old['language_rutledge_round'].values.tolist()
    pa = df_mm_old['language_paul'].values.tolist()
    mc = df_mm_old['language_meredith_ceil'].values.tolist()
    mf = df_mm_old['language_meredith_floor'].values.tolist()
    mr = df_mm_old['language_meredith_round'].values.tolist()
    ps = df_similar_old['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\01_old.tif')
    
    ##########################################################################
    # 筛选Age小于60的记录
    df_mm_old = df_mm[df_mm['Age'] < 60]
    df_similar_old = df_similar[df_similar['Age'] < 60]
    
    rc = df_mm_old['language_rutledge_ceil'].values.tolist()
    rf = df_mm_old['language_rutledge_floor'].values.tolist()
    rr = df_mm_old['language_rutledge_round'].values.tolist()
    pa = df_mm_old['language_paul'].values.tolist()
    mc = df_mm_old['language_meredith_ceil'].values.tolist()
    mf = df_mm_old['language_meredith_floor'].values.tolist()
    mr = df_mm_old['language_meredith_round'].values.tolist()
    ps = df_similar_old['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\02_young.tif')
    
    ##########################################################################
    # 筛选male的记录
    df_mm_res = df_mm[df_mm['SEX'] == 'Male']
    df_similar_res = df_similar[df_similar['SEX'] == 'Male']
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\03_male.tif')
    
    ##########################################################################
    # 筛选female的记录
    df_mm_res = df_mm[df_mm['SEX'] == 'Female']
    df_similar_res = df_similar[df_similar['SEX'] == 'Female']
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\04_female.tif')
    
    ##########################################################################
    # 筛选alert的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 0]
    df_similar_res = df_similar[df_similar['consciousness'] == 0]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\05_alert.tif')
    
    ###########################################################################
    # 筛选somnolence的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 2]
    df_similar_res = df_similar[df_similar['consciousness'] == 2]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\06_somnolence.tif')
    
    ###########################################################################
    # 筛选somnolence_state的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 3]
    df_similar_res = df_similar[df_similar['consciousness'] == 3]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\07_somnolence_state.tif')
    
    ##########################################################################
    # 筛选deep_somnolence的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 4]
    df_similar_res = df_similar[df_similar['consciousness'] == 4]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\08_deep_somnolence.tif')
    
    ###########################################################################
    # 筛选deep_somnolence_state的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 5]
    df_similar_res = df_similar[df_similar['consciousness'] == 5]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\09_deep_somnolence_state.tif')
    
    ###########################################################################
    # 筛选lethargy的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 6]
    df_similar_res = df_similar[df_similar['consciousness'] == 6]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\10_lethargy.tif')
    
    ##########################################################################
    # 筛选coma的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 9]
    df_similar_res = df_similar[df_similar['consciousness'] == 9]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\11_coma.tif')
    
    ##########################################################################
    # 筛选coma_like state的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 10]
    df_similar_res = df_similar[df_similar['consciousness'] == 10]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\12_coma_like_state.tif')
    
    #########################################################################
    # 筛选light_coma的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 11]
    df_similar_res = df_similar[df_similar['consciousness'] == 11]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\13_light_coma.tif')
    
    ##########################################################################
    # # 筛选light_comatose_state的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 12]
    df_similar_res = df_similar[df_similar['consciousness'] == 12]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\14_light_comatose_state.tif')
    
    #########################################################################
    # # 筛选moderate_coma的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 13]
    df_similar_res = df_similar[df_similar['consciousness'] == 13]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\15_moderate_coma.tif')
    
    #########################################################################
    # # 筛选deep_coma的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 14]
    df_similar_res = df_similar[df_similar['consciousness'] == 14]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\16_deep_coma.tif')

    #########################################################################
    # # # 筛选sedated_state的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 17]
    df_similar_res = df_similar[df_similar['consciousness'] == 17]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\17_sedated_state.tif')
    
    #########################################################################
    # # 筛选efga的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 19]
    df_similar_res = df_similar[df_similar['consciousness'] == 19]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\18_efga.tif')
    
    ##########################################################################
    # # 筛选suga的记录
    df_mm_res = df_mm[df_mm['consciousness'] == 20]
    df_similar_res = df_similar[df_similar['consciousness'] == 20]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\19_suga.tif')
    
    #########################################################################
    # # 筛选trauma的记录
    patient_id_list = df_icd[df_icd['Is_Trauma'] == True]['PATIENT_ID'].values.tolist()
    inp_no_list = df_icd[df_icd['Is_Trauma'] == True]['INP_NO'].values.tolist()
    # 读取df_mm的PATIENT_ID在patient_id_list，INP_NO在inp_no_list的记录
    df_mm_res = df_mm[(df_mm['PATIENT_ID'].isin(patient_id_list)) & (df_mm['INP_NO'].isin(inp_no_list))]
    df_similar_res = df_similar[(df_similar['PATIENT_ID'].isin(patient_id_list)) & (df_similar['INP_NO'].isin(inp_no_list))]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\20_trauma.tif')
    
    ##########################################################################
    # # 筛选non_trauma的记录
    patient_id_list = df_icd[df_icd['Is_Trauma'] == False]['PATIENT_ID'].values.tolist()
    inp_no_list = df_icd[df_icd['Is_Trauma'] == False]['INP_NO'].values.tolist()
    # 读取df_mm的PATIENT_ID在patient_id_list，INP_NO在inp_no_list的记录
    df_mm_res = df_mm[(df_mm['PATIENT_ID'].isin(patient_id_list)) & (df_mm['INP_NO'].isin(inp_no_list))]
    df_similar_res = df_similar[(df_similar['PATIENT_ID'].isin(patient_id_list)) & (df_similar['INP_NO'].isin(inp_no_list))]
    
    rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    rf = df_mm_res['language_rutledge_floor'].values.tolist()
    rr = df_mm_res['language_rutledge_round'].values.tolist()
    pa = df_mm_res['language_paul'].values.tolist()
    mc = df_mm_res['language_meredith_ceil'].values.tolist()
    mf = df_mm_res['language_meredith_floor'].values.tolist()
    mr = df_mm_res['language_meredith_round'].values.tolist()
    ps = df_similar_res['language_similar'].values.tolist()
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\21_non_trauma.tif')
