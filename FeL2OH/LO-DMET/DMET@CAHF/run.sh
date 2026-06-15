#!/usr/bin/env bash
#SBATCH -A hpc0006175276
#SBATCH --get-user-env
#SBATCH --nodes=1
#SBATCH --mail-type=end
#SBATCH --mail-user=1500017803@pku.edu.cn
#SBATCH -c 64
#SBATCH --qos=low
#SBATCH --partition=C064M0256G
#SBATCH -J 3d_SIM
#SBATCH -o jobid%j-%N.out

start_time=$(date +%s) # 记录开始时间
# 这里写入你的脚本内容
python CAHF-DMET-CAS.py
 
end_time=$(date +%s)   # 记录结束时间
execution_time=$(( end_time - start_time)) # 计算运行时间
 
echo "Script execution time (seconds): $execution_time"
