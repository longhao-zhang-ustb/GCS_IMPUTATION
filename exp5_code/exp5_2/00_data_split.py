import pandas as pd
from sklearn.model_selection import KFold

if __name__ == '__main__':
    file = r'exp5_code\\data\\20261116_dt_record_step6_control.csv'
    # 读取临床记录层面的信息
    df_clinical = pd.read_csv(file)
    patient_ids = df_clinical['subject_id'].unique()
    # 根据PATIENT_ID划分5折交叉验证数据集
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_pid_idx, test_pid_idx) in enumerate(kf.split(patient_ids)):
        train_pids = patient_ids[train_pid_idx]
        test_pids = patient_ids[test_pid_idx]
        df_donor = df_clinical[df_clinical['subject_id'].isin(train_pids)].reset_index(drop=True)
        df_eval = df_clinical[df_clinical['subject_id'].isin(test_pids)].reset_index(drop=True)
        # 保存到csv文件
        df_donor.to_csv(f'exp5_code\\exp5_2_data\\20261116_dt_record_step6_control_train_fold{fold}.csv', index=False)
        df_eval.to_csv(f'exp5_code\\exp5_2_data\\20261116_dt_record_step6_control_eval_fold{fold}.csv', index=False)
