import pandas as pd
from sklearn.model_selection import KFold

if __name__ == '__main__':
    file = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_del.csv'
    # 读取临床记录层面的信息
    df_clinical = pd.read_csv(file)
    patient_ids = df_clinical['PATIENT_ID'].unique()
    # 根据PATIENT_ID划分5折交叉验证数据集
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_pid_idx, test_pid_idx) in enumerate(kf.split(patient_ids)):
        train_pids = patient_ids[train_pid_idx]
        test_pids = patient_ids[test_pid_idx]
        df_donor = df_clinical[df_clinical['PATIENT_ID'].isin(train_pids)].reset_index(drop=True)
        df_eval = df_clinical[df_clinical['PATIENT_ID'].isin(test_pids)].reset_index(drop=True)
        # 保存到csv文件
        df_donor.to_csv(f'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_train_fold{fold}.csv', index=False)
        df_eval.to_csv(f'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_eval_fold{fold}.csv', index=False)