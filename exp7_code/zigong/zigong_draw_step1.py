import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
# 设置Times New Roman
plt.rcParams["font.sans-serif"] = ["Times New Roman"]

def plot_gcs_confusion_matrix(
    col1,
    col2,
    xlabel,
    ylabel = 'Observed categories',
    figsize=(6, 5),
    cmap="YlGnBu"
):

    # 使用全局数据
    global df_pm

    # 提取数据
    data = df_pm[[col1, col2]].copy()

    data[col1] = pd.to_numeric(data[col1], errors="coerce")
    data[col2] = pd.to_numeric(data[col2], errors="coerce")
    data = data.dropna()

    # 只保留有效分类
    data = data[
        data[col1].isin([0, 1, 2]) &
        data[col2].isin([0, 1, 2])
    ]

    if len(data) == 0:
        raise ValueError("没有有效的配对分类数据")

    # 0=轻度，1=中度，2=重度
    class_order = [2, 1, 0]
    class_labels = ["Severe", "Moderate", "Mild"]

    # 计算混淆矩阵
    cm = pd.crosstab(
        data[col1],
        data[col2]
    ).reindex(
        index=class_order,
        columns=class_order,
        fill_value=0
    )

    cm.index = class_labels
    cm.columns = class_labels

    # 计算行百分比
    cm_percent = cm.div(
        cm.sum(axis=1).replace(0, np.nan),
        axis=0
    ) * 100

    # 绘图
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        cm_percent,
        annot=False,
        cmap=cmap,
        vmin=0,
        vmax=100,
        linewidths=1,
        linecolor="white",
        # cbar_kws={"label": "Row percentage (%)"},
        ax=ax,
        cbar=False
    )

    # 标注人数和百分比
    for i in range(3):
        for j in range(3):

            count = cm.iloc[i, j]
            percent = cm_percent.iloc[i, j]

            # percent_text = (
            #     f"{percent:.2f}%"
            #     if pd.notna(percent)
            #     else "NA"
            # )

            color = (
                "white"
                if pd.notna(percent) and percent >= 55
                else "black"
            )

            ax.text(
                j + 0.5,
                i + 0.5,
                # f"{count:,}\n({percent_text})",
                f"{count:,}",
                ha="center",
                va="center",
                fontsize=22,
                color=color
            )

    ax.set_xlabel(xlabel, fontsize=22, weight='bold')
    ax.set_ylabel(ylabel, fontsize=22, weight='bold')

    ax.set_xticklabels(class_labels, rotation=0, fontsize=22)
    ax.set_yticklabels(class_labels, rotation=90, fontsize=22)

    plt.tight_layout()
    # 保存
    plt.savefig(f"exp7_code\\zigong\\figs\\zigong_to_be_filled_{col1}_{col2}_confusion_matrix.tif", dpi=300)
    # plt.show()
    plt.close()
    
    

def get_GCS_class(data, method):
    if method == 'rutledge_round':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_rutledge_round']
    elif method == 'rutledge_floor':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_rutledge_floor']
    elif method == 'rutledge_ceil':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_rutledge_ceil']
    elif method == 'paul':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_paul']
    elif method == 'meredith_round':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_meredith_round']
    elif method == 'meredith_floor':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_meredith_floor']
    elif method == 'meredith_ceil':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_meredith_ceil']
    elif method == 'similar':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language_similar']
    elif method == 'language':
        score = data['open_one\'s_eyes'] + data['motion'] + data['language']
    
    return 0 if score <= 15 and score >= 13 else 1 if score <= 12 and score >= 9 else 2


if __name__ == "__main__":
    
    pm_file = r'exp7_code\\zigong\\to_be_filled_data\\20261116_dt_record_18plus_5_miss_del_paper_methods.csv'
    ps_file = r'exp7_code\\zigong\\to_be_filled_data\\20261116_dt_record_18plus_5_miss_del_similar.csv'
    
    pm = pd.read_csv(pm_file)
    ps = pd.read_csv(ps_file)
    
    df_pm = pm[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']].copy()
    df_ps = ps[['language_similar']].copy()
    # 在df_pm_fold0中添加language_similar列
    df_pm['language_similar'] = df_ps['language_similar']
    df_pm['GCS_rutledge_round'] = df_pm.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm['GCS_rutledge_floor'] = df_pm.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm['GCS_rutledge_ceil'] = df_pm.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm['GCS_paul'] = df_pm.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm['GCS_meredith_round'] = df_pm.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm['GCS_meredith_floor'] = df_pm.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm['GCS_meredith_ceil'] = df_pm.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm['GCS_similar'] = df_pm.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_rutledge_floor',
        xlabel='RF categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_rutledge_ceil',
        xlabel='RC categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_meredith_round',
        xlabel='MR categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_meredith_floor',
        xlabel='MF categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_meredith_ceil',
        xlabel='MC categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='RR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_round',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='RR categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_rutledge_ceil',
        xlabel='RC categories',
        ylabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_meredith_round',
        xlabel='MR categories',
        ylabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_meredith_floor',
        xlabel='MF categories',
        ylabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_meredith_ceil',
        xlabel='MC categories',
        ylabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_floor',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='RF categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_ceil',
        col2='GCS_meredith_round',
        xlabel='MR categories',
        ylabel='RC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_ceil',
        col2='GCS_meredith_floor',
        xlabel='MF categories',
        ylabel='RC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_ceil',
        col2='GCS_meredith_ceil',
        xlabel='MC categories',
        ylabel='RC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_ceil',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='RC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_rutledge_ceil',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='RC categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_round',
        col2='GCS_meredith_floor',
        xlabel='MF categories',
        ylabel='MR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_round',
        col2='GCS_meredith_ceil',
        xlabel='MC categories',
        ylabel='MR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_round',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='MR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_round',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='MR categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_floor',
        col2='GCS_meredith_ceil',
        xlabel='MC categories',
        ylabel='MF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_floor',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='MF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_floor',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='MF categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_ceil',
        col2='GCS_paul',
        xlabel='SI categories',
        ylabel='MC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_meredith_ceil',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='MC categories'
    )
    ########################################
    plot_gcs_confusion_matrix(
        col1='GCS_paul',
        col2='GCS_similar',
        xlabel='PS categories',
        ylabel='SI categories'
    )