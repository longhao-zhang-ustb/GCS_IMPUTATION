import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import numpy as np

if __name__ == '__main__':
    file = r'exp1_code\\exp_data\\20261116_patient_icd.csv'
    df = pd.read_csv(file)
    
    # 获取df['Not_Miss'] = True的行
    df_not = df[df['Not_Miss'] == True]
    print(df_not['Is_Trauma'].value_counts())
    
    df_yes = df[df['Not_Miss'] == False]
    print(df_yes['Is_Trauma'].value_counts())

    # _, p_value = mannwhitneyu(df_not_miss_num, df_miss_num, alternative='two-sided', nan_policy='omit')
    table = np.array([[60, 136],
                      [21, 71]])
    # 检查性别分布是否差异显著
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    
    print('trauma分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    