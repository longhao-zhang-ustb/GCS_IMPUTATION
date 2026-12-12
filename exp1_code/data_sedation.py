import pandas as pd
from scipy.stats import chi2_contingency
import numpy as np

if __name__ == '__main__':

    file = r'database\\d20261127_zigong_sedation.csv'
    df_sedation = pd.read_csv(file)
    file = r'exp_data\\20261116_dt_record_18plus_5_not_miss_del.csv'
    df_full = pd.read_csv(file)
    file = r'exp_data\\20261116_dt_record_18plus_5_miss_del.csv'
    df_miss = pd.read_csv(file)

    # 读取df_sedation的PATIENT_ID
    patient_ids_sedation = df_sedation['PATIENT_ID'].values.tolist()
    # 读取df_full的PATIENT_ID
    patient_ids_full = df_full['PATIENT_ID'].values.tolist()
    # 交集
    patient_ids_intersect = list(set(patient_ids_sedation) & set(patient_ids_full))
    print(len(patient_ids_intersect))
    # 读取df_miss的PATIENT_ID
    patient_ids_miss = df_miss['PATIENT_ID'].values.tolist()
    # 交集
    patient_ids_intersect = list(set(patient_ids_sedation) & set(patient_ids_miss))
    print(len(patient_ids_intersect))
        
    table = np.array([[996, 355],
                      [659, 59]])
    
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    
    print('sedation患者分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    