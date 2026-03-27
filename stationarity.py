import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

# 전처리된 데이터를 불러옵니다.
processed_file_path = 'processed_2019_1.csv'
df = pd.read_csv(processed_file_path, encoding='euc-kr')

# 'Date'와 'Time' 열을 합쳐서 datetime 형식으로 변환합니다.
df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d.%m.%Y %H:%M')

# 'Datetime'을 인덱스로 설정합니다.
df.set_index('Datetime', inplace=True)

# 'Date'와 'Time' 열을 제거합니다.
df.drop(columns=['Date', 'Time'], inplace=True)

# 시계열 데이터의 정상성 확인
def test_stationarity(timeseries):
    # 이동 평균 & 표준편차 구하기
    rolmean = timeseries.rolling(window=12).mean()
    rolstd = timeseries.rolling(window=12).std()

    # 이동 평균과 표준 편차 시각화
    plt.figure(figsize=(10, 6))
    plt.plot(timeseries, color='blue', label='Original')
    plt.plot(rolmean, color='red', label='Rolling Mean')
    plt.plot(rolstd, color='black', label='Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.show(block=False)

    # Dickey-Fuller 테스트 수행
    print('Results of Dickey-Fuller Test:')
    dftest = adfuller(timeseries, autolag='AIC')
    dfoutput = pd.Series(dftest[0:4], index=['Test Statistic', 'p-value', '#Lags Used', 'Number of Observations Used'])
    for key, value in dftest[4].items():
        dfoutput['Critical Value (%s)' % key] = value
    print(dfoutput)

# 시계열 데이터 시각화 및 정상성 테스트
test_stationarity(df['power(MWh)'])

# 로그 변환을 통한 정상성 확보
ts_log = np.log(df['power(MWh)'])
plt.figure(figsize=(10, 6))
plt.plot(ts_log)
plt.title('Log Transformed Time Series')
plt.show()

# 로그 변환 후 정상성 테스트
test_stationarity(ts_log)

# 로그 변환 후 차분을 통한 정상성 확보
ts_log_diff = ts_log.diff().dropna()
plt.figure(figsize=(10, 6))
plt.plot(ts_log_diff)
plt.title('Log Transformed & Differenced Time Series')
plt.show()

# 차분 후 정상성 테스트
test_stationarity(ts_log_diff)

# 정상성 확보된 데이터를 파일로 저장
df['Log_Differenced'] = ts_log_diff
df.to_csv('stationary_2019.csv', index=True, encoding='euc-kr')
