import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import numpy as np
from itertools import chain
import ast
from tqdm import tqdm
tqdm.pandas()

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

if __name__ == '__main__':
    # 需要填充的生命体征列
    vital_cols = ['temperature','heart_rate', 'breathing', 'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 'Right_pupil_size']
    miss_file = r'exp5_code\\data\\20261116_dt_record_step6_to_be_filled.csv'
    df_miss = pd.read_csv(miss_file)
    not_miss_file = r'exp5_code\\data\\20261116_dt_record_step6_control.csv'
    df_not_miss = pd.read_csv(not_miss_file)
    
    # 按照subject_id分组
    miss_groups = df_miss.groupby('subject_id')
    not_miss_groups = df_not_miss.groupby('subject_id')
    # 统计每一组对应的icd_code_list是否全部为空
    miss_icd_code_counts = miss_groups['icd_code_list'].apply(lambda x: all(pd.isna(x)))
    not_miss_icd_code_counts = not_miss_groups['icd_code_list'].apply(lambda x: all(pd.isna(x)))
    # 统计每一组对应的icd_code_list是否全为{}
    miss_icd_empty = miss_groups['icd_code_list'].apply(lambda x: all(x == {}))
    not_miss_icd_empty = not_miss_groups['icd_code_list'].apply(lambda x: all(x == {}))
    
    # 打印统计
    print(miss_icd_code_counts.value_counts())
    print(not_miss_icd_code_counts.value_counts())
    print(miss_icd_empty.value_counts())
    print(not_miss_icd_empty.value_counts())
    # exit()
    
    # 遍历df_miss，检查是否有损伤编码
    df_miss['If_Trauma'] = df_miss.progress_apply(
        lambda row: check_trauma(
            row['icd_code_list'],
            row['icd_version']
        ),
        axis=1
    )
    df_miss.to_csv(miss_file.replace('.csv', '_trauma.csv'), index=False)
    
    # 遍历df_not_miss，检查是否有损伤编码
    df_not_miss['If_Trauma'] = df_not_miss.progress_apply(
        lambda row: check_trauma(
            row['icd_code_list'],
            row['icd_version']
        ),
        axis=1
    )
    df_not_miss.to_csv(not_miss_file.replace('.csv', '_trauma.csv'), index=False)
    
    