import pandas as pd
import numpy as np

def check_trauma(icd_code):
    if not isinstance(icd_code, list):
        return False
    for code in icd_code:
        code_str = str(code).strip().upper()
        
        # 筛选所有 S 开头的编码（S00-S99，即各类损伤、骨折、脑外伤等）
        if code_str.startswith('S'):
            return True
            
        # 筛选 T 段中属于创伤的编码（T00-T14 损伤，T07 多处损伤，T14 未特指部位损伤）
        if code_str.startswith('T'):
            try:
                # 提取 T 后面的前两位数字
                num = int(code_str[1:3])
                if 0 <= num <= 14:
                    return True
            except ValueError:
                pass
                
    return False

if __name__ == '__main__':
    icd_file = r'database\\dtICD.csv'
    df_icd = pd.read_csv(icd_file)
    df_merged = df_icd.groupby(['PATIENT_ID', 'INP_NO'])['ICD_Code'].apply(list).reset_index()
    df_merged['Is_Trauma'] = df_merged['ICD_Code'].apply(check_trauma)
    print(df_merged)
    not_miss_file = r'exp_data\\20261116_dt_record_18plus_5_not_miss_del.csv'
    not_miss_df = pd.read_csv(not_miss_file)
    not_miss_info = not_miss_df[['PATIENT_ID', 'INP_NO']]
    
    miss_file = r'exp_data\\20261116_dt_record_18plus_5_miss_del.csv'
    miss_df = pd.read_csv(miss_file)
    miss_info = miss_df[['PATIENT_ID', 'INP_NO']]
    
    # 遍历df_merged
    for index, row in df_merged.iterrows():
        if [row['PATIENT_ID'], row['INP_NO']] in not_miss_info.values.tolist():
            df_merged.at[index, 'Not_Miss'] = True
        elif [row['PATIENT_ID'], row['INP_NO']] in miss_info.values.tolist():
            df_merged.at[index, 'Not_Miss'] = False
        else:
            df_merged.at[index, 'Not_Miss'] = np.nan
    print(df_merged)
    
    # # 保存到csv文件
    df_merged.to_csv(r'exp1_code\\exp_data\\20261116_patient_icd.csv', index=False)
