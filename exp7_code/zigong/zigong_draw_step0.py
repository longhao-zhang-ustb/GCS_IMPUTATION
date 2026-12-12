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
    global df_pm_fold

    # 提取数据
    data = df_pm_fold[[col1, col2]].copy()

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
    plt.savefig(f"exp7_code\\zigong\\figs\\zigong_control_{col1}_{col2}_confusion_matrix.tif", dpi=300)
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
        

if __name__ == '__main__':
    
    fold0_pm = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold0_impute.csv'
    fold0_ps = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold0_similar.csv'
    
    fold1_pm = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold1_impute.csv'
    fold1_ps = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold1_similar.csv'
    
    fold2_pm = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold2_impute.csv'
    fold2_ps = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold2_similar.csv'
    
    fold3_pm = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold3_impute.csv'
    fold3_ps = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold3_similar.csv'
    
    fold4_pm = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold4_impute.csv'
    fold4_ps = r'exp7_code\\zigong\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold4_similar.csv'
    
    df_pm_fold0 = pd.read_csv(fold0_pm)
    df_ps_fold0 = pd.read_csv(fold0_ps)
    df_pm_fold0 = df_pm_fold0[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']]
    df_ps_fold0 = df_ps_fold0[['language_similar']]
    # 在df_pm_fold0中添加language_similar列
    df_pm_fold0['language_similar'] = df_ps_fold0['language_similar']
    df_pm_fold0['GCS_rutledge_round'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm_fold0['GCS_rutledge_floor'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm_fold0['GCS_rutledge_ceil'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm_fold0['GCS_paul'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm_fold0['GCS_meredith_round'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm_fold0['GCS_meredith_floor'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm_fold0['GCS_meredith_ceil'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm_fold0['GCS_similar'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    df_pm_fold0['GCS_language'] = df_pm_fold0.apply(lambda x: get_GCS_class(x, 'language'), axis=1)
    
    
    df_pm_fold1 = pd.read_csv(fold1_pm)
    df_ps_fold1 = pd.read_csv(fold1_ps)
    df_pm_fold1 = df_pm_fold1[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']]
    df_ps_fold1 = df_ps_fold1[['language_similar']]
    # 在df_pm_fold1中添加language_similar列
    df_pm_fold1['language_similar'] = df_ps_fold1['language_similar']
    df_pm_fold1['GCS_rutledge_round'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm_fold1['GCS_rutledge_floor'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm_fold1['GCS_rutledge_ceil'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm_fold1['GCS_paul'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm_fold1['GCS_meredith_round'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm_fold1['GCS_meredith_floor'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm_fold1['GCS_meredith_ceil'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm_fold1['GCS_similar'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    df_pm_fold1['GCS_language'] = df_pm_fold1.apply(lambda x: get_GCS_class(x, 'language'), axis=1)
    
    df_pm_fold2 = pd.read_csv(fold2_pm)
    df_ps_fold2 = pd.read_csv(fold2_ps)
    df_pm_fold2 = df_pm_fold2[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']]
    df_ps_fold2 = df_ps_fold2[['language_similar']]
    # 在df_pm_fold2中添加language_similar列
    df_pm_fold2['language_similar'] = df_ps_fold2['language_similar']
    df_pm_fold2['GCS_rutledge_round'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm_fold2['GCS_rutledge_floor'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm_fold2['GCS_rutledge_ceil'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm_fold2['GCS_paul'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm_fold2['GCS_meredith_round'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm_fold2['GCS_meredith_floor'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm_fold2['GCS_meredith_ceil'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm_fold2['GCS_similar'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    df_pm_fold2['GCS_language'] = df_pm_fold2.apply(lambda x: get_GCS_class(x, 'language'), axis=1)
    
    df_pm_fold3 = pd.read_csv(fold3_pm)
    df_ps_fold3 = pd.read_csv(fold3_ps)
    df_pm_fold3 = df_pm_fold3[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']]
    df_ps_fold3 = df_ps_fold3[['language_similar']]
    # 在df_pm_fold3中添加language_similar列
    df_pm_fold3['language_similar'] = df_ps_fold3['language_similar']
    df_pm_fold3['GCS_rutledge_round'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm_fold3['GCS_rutledge_floor'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm_fold3['GCS_rutledge_ceil'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm_fold3['GCS_paul'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm_fold3['GCS_meredith_round'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm_fold3['GCS_meredith_floor'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm_fold3['GCS_meredith_ceil'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm_fold3['GCS_similar'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    df_pm_fold3['GCS_language'] = df_pm_fold3.apply(lambda x: get_GCS_class(x, 'language'), axis=1)
    
    df_pm_fold4 = pd.read_csv(fold4_pm)
    df_ps_fold4 = pd.read_csv(fold4_ps)
    df_pm_fold4 = df_pm_fold4[['open_one\'s_eyes', 'motion', 'language', 'language_rutledge_round',
       'language_rutledge_floor', 'language_rutledge_ceil', 'language_paul',
       'language_meredith_round', 'language_meredith_floor',
       'language_meredith_ceil']]
    df_ps_fold4 = df_ps_fold4[['language_similar']]
    # 在df_pm_fold4中添加language_similar列
    df_pm_fold4['language_similar'] = df_ps_fold4['language_similar']
    df_pm_fold4['GCS_rutledge_round'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'rutledge_round'), axis=1)
    df_pm_fold4['GCS_rutledge_floor'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'rutledge_floor'), axis=1)
    df_pm_fold4['GCS_rutledge_ceil'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'rutledge_ceil'), axis=1)
    df_pm_fold4['GCS_paul'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'paul'), axis=1)
    df_pm_fold4['GCS_meredith_round'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'meredith_round'), axis=1)
    df_pm_fold4['GCS_meredith_floor'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'meredith_floor'), axis=1)
    df_pm_fold4['GCS_meredith_ceil'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'meredith_ceil'), axis=1)
    df_pm_fold4['GCS_similar'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'similar'), axis=1)
    df_pm_fold4['GCS_language'] = df_pm_fold4.apply(lambda x: get_GCS_class(x, 'language'), axis=1)
    
    # 按行拼接df_pm_fold0、df_pm_fold1、df_pm_fold2、df_pm_fold3、df_pm_fold4
    df_pm_fold = pd.concat([df_pm_fold0, df_pm_fold1, df_pm_fold2, df_pm_fold3, df_pm_fold4], axis=0)
    print(df_pm_fold)
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_rutledge_round',
        xlabel='RR categories'
    )

    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_rutledge_floor',
        xlabel='RF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_rutledge_ceil',
        xlabel='RC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_meredith_round',
        xlabel='MR categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_meredith_floor',
        xlabel='MF categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_meredith_ceil',
        xlabel='MC categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_paul',
        xlabel='SI categories'
    )
    
    plot_gcs_confusion_matrix(
        col1='GCS_language',
        col2='GCS_similar',
        xlabel='PS categories'
    )
    
    
