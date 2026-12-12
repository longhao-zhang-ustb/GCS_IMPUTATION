import pandas as pd

if __name__ == '__main__':
    
    file_all = r'exp6_code\\zigong_data\\database\\dtNursingChart.csv'
    file_pid = r'exp6_code\\zigong_data\\database\dtBaseline.csv'
    
    df_all = pd.read_csv(file_all)
    df_pid = pd.read_csv(file_pid)
    
    # 保留df_pid的PATIENT_ID和INP_NO    
    df_pid = df_pid[['PATIENT_ID', 'INP_NO']]
    
    # 根据INP_NO合并df_all和df_pid
    df_all = pd.merge(df_all, df_pid, on='INP_NO', how='left')
    
    # 保留需要的列
    df_all = df_all[['PATIENT_ID', 'INP_NO', 'temperature', 'heart_rate', 'breathing', 
                     'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low',
                     'consciousness', 'Left_pupil_size', 'Right_pupil_size', 'open_one\'s_eyes', 'motion',
                     'language', 'ChartTime']]
    
    
    # 保存到csv文件
    df_all.to_csv(r'exp6_code\\zigong_data\\database\\20261128_dt_record_18plus_step0.csv', index=False)
