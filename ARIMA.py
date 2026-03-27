import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# 저장된 전처리된 데이터를 불러오기
processed_file_path = 'processed_2019.csv'
df = pd.read_csv(processed_file_path, encoding='euc-kr')

# 'Date'와 'Time' 열을 합쳐서 datetime 형식으로 변환
df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d.%m.%Y %H:%M')

# 'Datetime'을 인덱스로 설정
df.set_index('Datetime', inplace=True)

# 'Date'와 'Time' 열을 제거
df.drop(columns=['Date', 'Time'], inplace=True)

# 시계열 데이터에 빈도를 설정
df = df.asfreq('H')

# 데이터 범위 확인
print("Data range:", df.index.min(), "to", df.index.max())

# 데이터를 numpy 배열로 변환
data = df['power(MWh)'].values

# 학습 데이터와 테스트 데이터로 분할
train_size = int(len(data) * 0.8)
train_data, test_data = data[:train_size], data[train_size:]

# ARIMA 모델 학습
model = ARIMA(train_data, order=(5, 1, 0))
model_fit = model.fit()

# 테스트 데이터 예측
test_start = len(train_data)
test_end = len(data) - 1
predictions = model_fit.predict(start=test_start, end=test_end, typ='levels')

# 학습 및 테스트 데이터에 대한 성능 평가
train_predictions = model_fit.predict(start=1, end=train_size, typ='levels')
test_rmse = np.sqrt(mean_squared_error(test_data, predictions))
train_rmse = np.sqrt(mean_squared_error(train_data, train_predictions))

print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)

# 시각화
plt.figure(figsize=(14, 7))
plt.plot(df.index, df['power(MWh)'], label='Actual', color='blue')
plt.plot(df.index[1:train_size+1], train_predictions, label='Train Predictions', linestyle='--', color='green')
plt.plot(df.index[train_size:], predictions, label='Test Predictions', linestyle='--', color='red')
plt.xlabel('Date+Time')
plt.ylabel('Consumption (MWh)')
plt.title('Hourly Electricity Consumption Forecast using ARIMA')
plt.legend()
plt.show()
