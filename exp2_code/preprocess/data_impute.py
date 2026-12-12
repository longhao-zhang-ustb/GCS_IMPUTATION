import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer 

if __name__ == '__main__':
    fold = 4
    # 需要填充的生命体征列
    vital_cols = ['temperature','heart_rate', 'breathing', 'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 'Right_pupil_size']
    miss_file = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '.csv'
    df_miss = pd.read_csv(miss_file)
    not_miss_file = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_train_fold' + str(fold) + '.csv'
    df_not_miss = pd.read_csv(not_miss_file)
    # 提取生命体征列
    X_train_vitals = df_not_miss[vital_cols]
    X_test_vitals = df_miss[vital_cols]
    # 迭代填充器
    imputer = IterativeImputer(
        max_iter=20,          # 最大迭代轮数
        random_state=42       # 固定随机种子便于复现
    )
    imputer.fit(X_train_vitals)
    train_vitals_imputed = pd.DataFrame(
        imputer.transform(X_train_vitals),
        columns=vital_cols,
        index=X_train_vitals.index
    )
    test_vitals_imputed = pd.DataFrame(
        imputer.transform(X_test_vitals),
        columns=vital_cols,
        index=X_test_vitals.index
    )
    # 基准集和评估集去掉需要填充的列
    train_not_imputed = df_not_miss.drop(columns=vital_cols)
    test_not_imputed = df_miss.drop(columns=vital_cols)
    # 把填充好的生命体征列和未改动的列合并
    df_base = pd.concat([train_not_imputed, train_vitals_imputed], axis=1)
    df_eval = pd.concat([test_not_imputed, test_vitals_imputed], axis=1)
    # 保存到csv文件
    df_base.to_csv(f'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_train_fold{fold}_impute.csv', index=False)
    df_eval.to_csv(f'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_eval_fold{fold}_impute.csv', index=False)
