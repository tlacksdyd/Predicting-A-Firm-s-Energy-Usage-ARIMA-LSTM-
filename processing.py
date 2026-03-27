import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# CSV 파일에서 데이터를 불러옵니다.
file_path = '2019.csv'
df = pd.read_csv(file_path, encoding='euc-kr')

# 전력사용량 데이터가 '전력량(MWh)' 열에 있다고 가정합니다.
power_usage = df['전력량(MWh)']

# 결측치 대체 전 결측치 개수 확인
missing_values_before = power_usage.isna().sum()

# 평균과 표준편차를 계산합니다.
mean = np.mean(power_usage)
std_dev = np.std(power_usage)

# 3시그마 범위 계산
lower_bound = mean - 3 * std_dev
upper_bound = mean + 3 * std_dev

# 3시그마 범위 내의 데이터 선택
filtered_power_usage = power_usage[(power_usage >= lower_bound) & (power_usage <= upper_bound)]

# 최빈값 계산
mode_value = filtered_power_usage.mode()[0]

# 3시그마 범위를 벗어난 값들을 최빈값으로 대체하기 전 이상치 개수 계산
outliers_count_before = np.sum((power_usage < lower_bound) | (power_usage > upper_bound))

# 3시그마 범위를 벗어난 값들을 최빈값으로 대체
power_usage = np.where((power_usage < lower_bound) | (power_usage > upper_bound), mode_value, power_usage)

# 이상치 대체 후 이상치 개수 계산
outliers_count_after = np.sum((power_usage < lower_bound) | (power_usage > upper_bound))

# '전력량(MWh)' 열의 결측치를 최빈값으로 대체
df['전력량(MWh)'].fillna(mode_value, inplace=True)

# 결측치 대체 후 결측치 개수 확인
missing_values_after = df['전력량(MWh)'].isna().sum()

# 대체된 데이터로 새로운 데이터프레임 생성
df['전력량(MWh)'] = power_usage

# 전처리된 데이터를 파일로 저장
df.to_csv('processed_2019.csv', index=False, encoding='euc-kr')

# 결과 확인을 위한 출력
print(f"Mean: {mean}")
print(f"Standard Deviation: {std_dev}")
print(f"Lower Bound: {lower_bound}")
print(f"Upper Bound: {upper_bound}")
print(f"Mode Value: {mode_value}")
print(f"Number of outliers before: {outliers_count_before}")
print(f"Number of outliers after: {outliers_count_after}")
print(f"Missing values before: {missing_values_before}")
print(f"Missing values after: {missing_values_after}")
print(df.head())

# 데이터의 정규분포 시각화
xmin, xmax = min(power_usage), max(power_usage)
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, mean, std_dev)

plt.figure(figsize=(10, 6))
plt.hist(power_usage, bins=30, density=True, alpha=0.6, color='b', label='Filtered Data')

plt.plot(x, p, 'k', linewidth=2, label='Normal Distribution')
plt.xlabel('Power Consumption (MWh)')
plt.ylabel('Density')
plt.title('Power Consumption and Normal Distribution after 3-Sigma Filtering')
plt.legend(loc='best')
plt.show()
