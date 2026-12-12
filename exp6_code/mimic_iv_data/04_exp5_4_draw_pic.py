import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import wilcoxon
from tqdm import tqdm
import matplotlib.colors as mcolors
import ast
from tqdm import tqdm
tqdm.pandas()

# 设置字体Times New Roman
plt.rcParams['font.sans-serif'] = ['Times New Roman']

"""
['subject_id', 'age', 'gender', 'consciousness', 'gcs_motor', 'gcs_eyes',
       'gcs_verbal', 'gcs_unable', 'icd_code_list', 'icd_version',
       'temperature', 'heart_rate', 'resp_rate', 'spo2', 'sbp', 'dbp',
       'left_pupil_size', 'right_pupil_size', 'verbal_rutledge_round',
       'verbal_rutledge_floor', 'verbal_rutledge_ceil', 'verbal_paul',
       'verbal_meredith_round', 'verbal_meredith_floor',
       'verbal_meredith_ceil']
"""

def check_trauma(icd_code, icd_version):
    
    if pd.isna(icd_code):
        return np.nan
    
    if len(icd_code[1:-1].strip()) == 0:
        return np.nan

    if isinstance(icd_code, str):
        try:
            icd_code = ast.literal_eval(icd_code)
        except (ValueError, SyntaxError):
            return False

    # 同时兼容 list 和 set
    if not isinstance(icd_code, (list, set, tuple)):
        return False

    try:
        icd_version = int(float(icd_version))
    except (ValueError, TypeError):
        return False

    for code in icd_code:
        code_str = str(code).strip().upper().replace('.', '')

        # ICD-10-CM：S00-S99
        if icd_version == 10:
            if len(code_str) >= 3 and code_str.startswith('S'):
                try:
                    num = int(code_str[1:3])
                    if 0 <= num <= 99:
                        return True
                except ValueError:
                    pass

            # ICD-10-CM：T00-T14
            if code_str.startswith('T'):
                try:
                    num = int(code_str[1:3])
                    if 0 <= num <= 14:
                        return True
                except ValueError:
                    pass

        # ICD-9-CM：800-959
        elif icd_version == 9:
            try:
                num = int(code_str[:3])
                if 800 <= num <= 959:
                    return True
            except ValueError:
                pass

    return False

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
    
if __name__ == '__main__':
    many_method_file_impute = r'exp6_code\\mimic_iv_data\\data\\20261116_dt_record_step6_sedation_pm_impute.csv'
    similar_impute = r'exp6_code\\mimic_iv_data\\data\\20261116_dt_record_step6_sedation_ps_impute.csv'
    
    df_mm = pd.read_csv(many_method_file_impute)
    df_similar = pd.read_csv(similar_impute)
    
    method_names = ['RC', 'RF', 'RR', 'SI', 'MC', 'MF', 'MR', 'PS']
    
    rc = df_mm['verbal_rutledge_ceil'].values.tolist()
    rf = df_mm['verbal_rutledge_floor'].values.tolist()
    rr = df_mm['verbal_rutledge_round'].values.tolist()
    pa = df_mm['verbal_paul'].values.tolist()
    mc = df_mm['verbal_meredith_ceil'].values.tolist()
    mf = df_mm['verbal_meredith_floor'].values.tolist()
    mr = df_mm['verbal_meredith_round'].values.tolist()
    ps = df_similar['verbal_similar'].values.tolist()
    print('患者记录数量: ', len(rc), len(ps))
    
    sub_matrix = np.array([rc, rf, rr, pa, mc, mf, mr, ps]).T
    plot_network_with_ci_linestyle(sub_matrix, method_names, r'exp6_code\\mimic_iv_data\\figs\\13_sedation_mimic.tif')