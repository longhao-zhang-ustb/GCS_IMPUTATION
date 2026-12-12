import pandas as pd
import numpy as np
from scipy.spatial.distance import mahalanobis
from scipy.stats import mode
from tqdm import tqdm

FEATURES = ['temperature', 'heart_rate', 'breathing', 'Blood_oxygen_saturation',
            'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size',
            'Right_pupil_size', "open_one's_eyes", 'motion']

def patient_similarity(eval_data, base_no_verbal_data, base_verbal_data, inv_cov, inv_cov_all):
    x = np.array([eval_data[f] for f in FEATURES], dtype=float)

    # 睁眼分和运动分都相同
    mask = (base_no_verbal_data[:, -2:] == x[-2:]).all(axis=1)
    sub_feats = base_no_verbal_data[mask]
    sub_verbal = base_verbal_data[mask]
    
    if sub_feats.shape[0] == 0:
        sub_feats = base_no_verbal_data
        sub_verbal = base_verbal_data
        diff = sub_feats - x  
        d = np.sqrt(np.einsum('ij,jk,ik->i', diff, inv_cov_all, diff))
        min_val = d.min()
        min_indices = np.where(d == min_val)[0]
        return mode(sub_verbal[min_indices], keepdims=False).mode

    # 距离计算
    diff = sub_feats[:, :-2] - x[:-2]
    d = np.sqrt(np.einsum('ij,jk,ik->i', diff, inv_cov, diff))
    min_val = d.min()
    min_indices = np.where(d == min_val)[0]
    return mode(sub_verbal[min_indices], keepdims=False).mode

if __name__ == '__main__':
    fold =  4
    base_file = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_train_fold' + str(fold) + '_impute.csv'
    eval_file = r'exp2_code\\20261116_exp2_data\\20261116_dt_record_18plus_5_not_miss_eval_fold' + str(fold) + '_impute.csv'
    df_base = pd.read_csv(base_file)
    df_base_array = df_base[['temperature', 'heart_rate', 'breathing', 'Blood_oxygen_saturation', 
                             'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 
                             'Right_pupil_size', 'open_one\'s_eyes', 'motion', 'language']].values.tolist()
    
    df_eval = pd.read_csv(eval_file)
    df_base_no_verbal_array = np.array(df_base_array)[:, :-1]
    cov_all = np.cov(df_base_no_verbal_array.T)
    inv_cov_all = np.linalg.inv(cov_all)
    
    base_8feat = df_base_no_verbal_array[:, :-2]
    cov = np.cov(base_8feat.T)
    inv_cov = np.linalg.inv(cov)
    df_base_verbal_array = np.array(df_base_array)[:, -1]
    
    tqdm.pandas(desc="Calculating verbal")
    df_eval['language_similar'] = df_eval.progress_apply(
        lambda row: patient_similarity(row, df_base_no_verbal_array, df_base_verbal_array, inv_cov, inv_cov_all), 
        axis=1
    )
    
    df_eval.to_csv(f'exp2_code\\20261116_exp2_impute_data\\20261116_exp2_dt_record_18plus_5_not_miss_eval_fold{fold}_similar.csv', index=False)
