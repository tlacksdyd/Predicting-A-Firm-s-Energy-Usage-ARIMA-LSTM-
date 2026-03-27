import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# 저장된 전처리된 데이터 불러오기
processed_file_path = 'stationary_2019.csv'
df = pd.read_csv(processed_file_path, encoding='euc-kr')

# 'Date'와 'Time' 열을 합쳐서 datetime 형식으로 변환
df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d.%m.%Y %H:%M')

# 'Datetime'을 인덱스로 설정
df.set_index('Datetime', inplace=True)

# 'Date'와 'Time' 열 제거
df.drop(columns=['Date', 'Time'], inplace=True)

# 시계열 데이터에 빈도 설정
df = df.asfreq('H')

# 데이터를 numpy 배열로 변환
data = df['LD'].values 

# 학습 데이터와 검증 데이터로 분할
train_size = int(len(data) * 0.8)
train_data, val_data = data[:train_size], data[train_size:]

# 최적의 ARIMA 모델 찾기
best_rmse = float('inf')
best_order = None

for p in range(3):
    for d in range(3):
        for q in range(3):
            try:
                order = (p, d, q)
                model = ARIMA(train_data, order=order)
                model_fit = model.fit()
                predictions = model_fit.predict(start=len(train_data), end=len(train_data)+len(val_data)-1, typ='levels')
                rmse = np.sqrt(mean_squared_error(val_data, predictions))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_order = order
            except:
                continue

print("Best ARIMA Order:", best_order)
print("Best Validation RMSE:", best_rmse)

# 최적의 모델로 학습 데이터를 사용하여 모델 학습
model = ARIMA(train_data, order=best_order)
model_fit = model.fit()

# 연속적으로 하루(24시간) 앞을 예측
history = [x for x in train_data]
predictions = []

steps = 24  # 하루 단위로 예측

for t in range(0, len(val_data), steps):
    model = ARIMA(history, order=best_order)
    model_fit = model.fit()
    yhat = model_fit.forecast(steps=steps)
    predictions.extend(yhat)
    history.extend(val_data[t:t+steps])

# 검증 데이터의 길이에 맞추어 예측 결과 자르기
predictions = predictions[:len(val_data)]

# 시각화
plt.figure(figsize=(14, 7))
plt.plot(df.index, df['LD'], label='Actual', color='blue')
plt.plot(df.index[train_size:], predictions, label='Predictions', linestyle='--', color='red')
plt.xlabel('Date+Time')
plt.ylabel('Consumption')
plt.title('Hourly Electricity Consumption Forecast using ARIMA (Rolling Forecast)')
plt.legend()
plt.show()

# RMSE 계산
rmse = np.sqrt(mean_squared_error(val_data, predictions))
print("Test RMSE:", rmse)
