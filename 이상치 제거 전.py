import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# CSV 파일에서 데이터를 불러옵니다.
file_path = "C:\\Users\\User\\Desktop\\energy\\2019.csv"
df = pd.read_csv(file_path, encoding = 'euc-kr')

# 전력사용량 데이터가 B열에 있다고 가정합니다.
power_usage = df.iloc[:,1]

# 평균과 표준편차를 계산합니다.
mean = np.mean(power_usage)
print("평균 : ", mean)
std_dev = np.std(power_usage)
print("표준편차: ", std_dev)

# 데이터의 정규분포를 시각화합니다.
xmin, xmax = min(power_usage), max(power_usage)
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, mean, std_dev)

# 실제 데이터의 히스토그램과 정규분포 곡선을 함께 플롯합니다.
plt.figure(figsize=(10, 6))
plt.hist(power_usage, bins=30, density=True, alpha=0.6, color='b', label='Actual Data')

plt.plot(x, p, 'k', linewidth=2, label='Normal Distribution')
plt.xlabel('Power Consumption')
plt.ylabel('Density')
plt.title('Power Consumption and Normal Distribution')
plt.legend(loc='best')
plt.show()
