import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import wilcoxon
from tqdm import tqdm
import krippendorff
import matplotlib.colors as mcolors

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
    n = len(y1)
    if n == 0: return 0.0
    if np.array_equal(y1, y2): return 0.0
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
                               label_threshold=0.60, 
                               ci_vmin=0.0, ci_vmax=0.50):
    """
    绘图：线宽 = 一致率，颜色 = 95% CI 宽度 (蓝->绿->橙->深红)
    """
    n_methods = len(method_names)
    agree_matrix = np.zeros((n_methods, n_methods))
    ci_width_matrix = np.zeros((n_methods, n_methods))

    print("正在计算两两方法的一致率和 95% CI 宽度...")
    for i in tqdm(range(n_methods), desc="计算指标"):
        for j in range(i, n_methods):
            if i == j:
                agree_matrix[i, j] = 1.0
                ci_width_matrix[i, j] = 0.0
            else:
                agree_matrix[i, j] = np.mean(sub_matrix[:, i] == sub_matrix[:, j])
                agree_matrix[j, i] = agree_matrix[i, j]
                ci_w = bootstrap_agreement_ci(sub_matrix[:, i], sub_matrix[:, j])
                ci_width_matrix[i, j] = ci_w
                ci_width_matrix[j, i] = ci_w

    df_agree = pd.DataFrame(agree_matrix, index=method_names, columns=method_names)
    df_ci = pd.DataFrame(ci_width_matrix, index=method_names, columns=method_names)

    # ================= 开始绘图 =================
    fig, ax = plt.subplots(figsize=(11, 10), facecolor='white')
    G = nx.Graph()
    G.add_nodes_from(method_names)
    
    edges = []
    edge_weights = {}
    edge_ci_widths = {}
    edge_labels = {}
    
    for i in range(n_methods):
        for j in range(i+1, n_methods):
            agree = df_agree.iloc[i, j]
            ci_w = df_ci.iloc[i, j]
            
            if agree >= agree_threshold:
                u, v = method_names[i], method_names[j]
                G.add_edge(u, v)
                edges.append((u, v))
                edge_weights[(u, v)] = agree
                edge_ci_widths[(u, v)] = ci_w
                
                if agree >= label_threshold:
                    edge_labels[(u, v)] = f"{agree:.2f}"

    pos = nx.circular_layout(G, scale=1.0)
    
    # 画节点
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color='white', edgecolors='#333333', 
                           node_size=4500, linewidths=2)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color='#333333', 
                            font_size=28, font_weight='bold')

    # 【核心设置】：线宽映射一致率
    def get_width(agree_val):
        return 1.5 + (agree_val - agree_threshold) / (1.0 - agree_threshold) * 8

    # 使用 'turbo' 色带（深蓝->浅蓝->绿->黄->橙->深红），它比 Spectral 颜色更浓郁，不会有看不清的浅色
    cmap = plt.cm.turbo 
    norm = mcolors.Normalize(vmin=ci_vmin, vmax=ci_vmax)

    # 逐条画线（因为每条线的颜色由 CI 宽度决定）
    for u, v in edges:
        agree = edge_weights[(u, v)]
        ci_w = edge_ci_widths[(u, v)]
        
        # 根据 CI 宽度提取颜色
        color = cmap(norm(ci_w))
        
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], ax=ax,
                               width=get_width(agree),
                               edge_color=[color], style='solid', alpha=0.9)

    # 画标签
    if edge_labels:
        for (u, v), label in edge_labels.items():
            pos_ratio = 0.35 if u < v else 0.65
            nx.draw_networkx_edge_labels(
                G, pos, 
                edge_labels={(u, v): label}, 
                ax=ax, font_size=28, 
                font_weight='bold', font_color="#D30A0A",
                bbox=dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.9),
                label_pos=pos_ratio
            )

    # 图例：粗细说明
    # from matplotlib.lines import Line2D
    # legend_elements = [
    #     Line2D([0], [0], color='gray', lw=8, label='Thick: High agreement'),
    #     Line2D([0], [0], color='gray', lw=2, label='Thin: Low agreement')
    # ]
    # ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.0, 1.05), 
    #           ncol=1, frameon=False, fontsize=14)
    
    # 颜色条：说明 CI 宽度
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=-0.005)
    cbar.set_label('95% CI Width (Purple: Narrow, Red: Wide)', fontsize=22)
    cbar.ax.tick_params(labelsize=22)

    ax.axis('off')
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    plt.tight_layout()
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close()
    # plt.show()

if __name__ == '__main__':
    many_method_file_impute = r'exp4_code\\data\\20261116_dt_record_18plus_5_miss_del_paper_methods.csv'
    similar_impute = r'exp4_code\\data\\20261116_dt_record_18plus_5_miss_del_similar.csv'
    icd_file = r'exp1_code\\exp_data\\20261116_patient_icd.csv'
    df_mm = pd.read_csv(many_method_file_impute)
    df_similar = pd.read_csv(similar_impute)
    df_icd = pd.read_csv(icd_file)
    
    method_names = ['RC', 'RF', 'RR', 'SI', 'MC', 'MF', 'MR', 'PS']
    
    ##########################################################################
    # # 筛选Age大于等于60的记录
    # df_mm_old = df_mm[df_mm['Age'] >= 60]
    # df_similar_old = df_similar[df_similar['Age'] >= 60]
    
    # rc = df_mm_old['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_old['language_rutledge_floor'].values.tolist()
    # rr = df_mm_old['language_rutledge_round'].values.tolist()
    # pa = df_mm_old['language_paul'].values.tolist()
    # mc = df_mm_old['language_meredith_ceil'].values.tolist()
    # mf = df_mm_old['language_meredith_floor'].values.tolist()
    # mr = df_mm_old['language_meredith_round'].values.tolist()
    # ps = df_similar_old['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\01_old.tif')
    # exit()

    ##########################################################################
    # # 筛选Age小于60的记录
    # df_mm_old = df_mm[df_mm['Age'] < 60]
    # df_similar_old = df_similar[df_similar['Age'] < 60]
    
    # rc = df_mm_old['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_old['language_rutledge_floor'].values.tolist()
    # rr = df_mm_old['language_rutledge_round'].values.tolist()
    # pa = df_mm_old['language_paul'].values.tolist()
    # mc = df_mm_old['language_meredith_ceil'].values.tolist()
    # mf = df_mm_old['language_meredith_floor'].values.tolist()
    # mr = df_mm_old['language_meredith_round'].values.tolist()
    # ps = df_similar_old['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\02_young.tif')
    # exit()
    ##########################################################################
    # # 筛选male的记录
    # df_mm_res = df_mm[df_mm['SEX'] == 'Male']
    # df_similar_res = df_similar[df_similar['SEX'] == 'Male']
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\03_male.tif')
    # exit()
    ##########################################################################
    # # 筛选female的记录
    # df_mm_res = df_mm[df_mm['SEX'] == 'Female']
    # df_similar_res = df_similar[df_similar['SEX'] == 'Female']
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\04_female.tif')
    # exit()
    ##########################################################################
    # # 筛选alert的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 0]
    # df_similar_res = df_similar[df_similar['consciousness'] == 0]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\05_alert.tif')
    # exit()
    ###########################################################################
    # # 筛选somnolence的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 2]
    # df_similar_res = df_similar[df_similar['consciousness'] == 2]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\06_somnolence.tif')
    # exit()
    ###########################################################################
    # # 筛选somnolence_state的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 3]
    # df_similar_res = df_similar[df_similar['consciousness'] == 3]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\07_somnolence_state.tif')
    # exit()
    ##########################################################################
    # # 筛选deep_somnolence的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 4]
    # df_similar_res = df_similar[df_similar['consciousness'] == 4]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\08_deep_somnolence.tif')
    # exit()
    ###########################################################################
    # # 筛选deep_somnolence_state的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 5]
    # df_similar_res = df_similar[df_similar['consciousness'] == 5]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\09_deep_somnolence_state.tif')
    # exit()
    ###########################################################################
    # # 筛选lethargy的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 6]
    # df_similar_res = df_similar[df_similar['consciousness'] == 6]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\10_lethargy.tif')
    # exit()
    ##########################################################################
    # # 筛选coma的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 9]
    # df_similar_res = df_similar[df_similar['consciousness'] == 9]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\11_coma.tif')
    # exit()
    ##########################################################################
    # # 筛选coma_like state的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 10]
    # df_similar_res = df_similar[df_similar['consciousness'] == 10]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\12_coma_like_state.tif')
    # exit()
    #########################################################################
    # # 筛选light_coma的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 11]
    # df_similar_res = df_similar[df_similar['consciousness'] == 11]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\13_light_coma.tif')
    # exit()
    ##########################################################################
    # # # 筛选light_comatose_state的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 12]
    # df_similar_res = df_similar[df_similar['consciousness'] == 12]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\14_light_comatose_state.tif')
    # exit()
    #########################################################################
    # # # 筛选moderate_coma的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 13]
    # df_similar_res = df_similar[df_similar['consciousness'] == 13]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\15_moderate_coma.tif')
    # exit()
    #########################################################################
    # # # 筛选deep_coma的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 14]
    # df_similar_res = df_similar[df_similar['consciousness'] == 14]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\16_deep_coma.tif')
    # exit()
    #########################################################################
    # # # # 筛选sedated_state的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 17]
    # df_similar_res = df_similar[df_similar['consciousness'] == 17]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\17_sedated_state.tif')
    # exit()
    #########################################################################
    # # # 筛选efga的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 19]
    # df_similar_res = df_similar[df_similar['consciousness'] == 19]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\18_efga.tif')
    # exit()
    ##########################################################################
    # # # 筛选suga的记录
    # df_mm_res = df_mm[df_mm['consciousness'] == 20]
    # df_similar_res = df_similar[df_similar['consciousness'] == 20]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\19_suga.tif')
    # exit()
    #########################################################################
    # # # 筛选trauma的记录
    # patient_id_list = df_icd[df_icd['Is_Trauma'] == True]['PATIENT_ID'].values.tolist()
    # inp_no_list = df_icd[df_icd['Is_Trauma'] == True]['INP_NO'].values.tolist()
    # # 读取df_mm的PATIENT_ID在patient_id_list，INP_NO在inp_no_list的记录
    # df_mm_res = df_mm[(df_mm['PATIENT_ID'].isin(patient_id_list)) & (df_mm['INP_NO'].isin(inp_no_list))]
    # df_similar_res = df_similar[(df_similar['PATIENT_ID'].isin(patient_id_list)) & (df_similar['INP_NO'].isin(inp_no_list))]
    
    # rc = df_mm_res['language_rutledge_ceil'].values.tolist()
    # rf = df_mm_res['language_rutledge_floor'].values.tolist()
    # rr = df_mm_res['language_rutledge_round'].values.tolist()
    # pa = df_mm_res['language_paul'].values.tolist()
    # mc = df_mm_res['language_meredith_ceil'].values.tolist()
    # mf = df_mm_res['language_meredith_floor'].values.tolist()
    # mr = df_mm_res['language_meredith_round'].values.tolist()
    # ps = df_similar_res['language_similar'].values.tolist()
    # print('患者记录数量: ', len(rc))
    
    # sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    # plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\20_trauma.tif')
    # exit()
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
    print('患者记录数量: ', len(rc))
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp4_code\\figs\\21_non_trauma.tif')
