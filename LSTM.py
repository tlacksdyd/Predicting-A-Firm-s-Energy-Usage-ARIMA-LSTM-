import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_squared_error

# 저장된 전처리된 데이터를 불러오기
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
data = df['LD'].values.reshape(-1, 1) 

# 데이터 스케일링
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# 학습 데이터와 테스트 데이터로 분할
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# 학습 데이터셋 생성 함수
def create_dataset(dataset, time_steps=1):
    X, y = [], []
    for i in range(len(dataset) - time_steps):
        X.append(dataset[i:(i + time_steps), 0])
        y.append(dataset[i + time_steps, 0])
    return np.array(X), np.array(y)

time_steps = 24  # 시간 단위 예측을 위해 24로 설정
X_train, y_train = create_dataset(train_data, time_steps)
X_test, y_test = create_dataset(test_data, time_steps)

# 데이터를 LSTM 입력 형식에 맞게 변환
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# LSTM 모델 생성
model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    LSTM(units=50),
    Dense(units=1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# 모델 학습
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# 예측
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

# 예측 결과를 스케일링 역변환
train_predictions = scaler.inverse_transform(train_predictions)
y_train = scaler.inverse_transform(y_train.reshape(-1, 1))
test_predictions = scaler.inverse_transform(test_predictions)
y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

# 학습 및 테스트 데이터에 대한 성능 평가
train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)

train_end_index = time_steps + len(train_predictions)
test_start_index = train_end_index
test_end_index = test_start_index + len(test_predictions)

print(f"Train Data Range: {df.index[time_steps]} to {df.index[train_end_index-1]}")
print(f"Test Data Range: {df.index[test_start_index]} to {df.index[test_end_index-1]}")


# 시각화
plt.figure(figsize=(14, 7))
plt.plot(df.index[:-time_steps], df['LD'][:-time_steps], label='Actual', color='blue')
plt.plot(df.index[time_steps:time_steps+len(train_predictions)], train_predictions, label='Train Predictions', linestyle='--', color='green')
plt.plot(df.index[time_steps+len(train_predictions):time_steps+len(train_predictions)+len(test_predictions)], test_predictions, label='Test Predictions', linestyle='--', color='red')
plt.xlabel('Date+Time')
plt.ylabel('Consumption')
plt.title('Hourly Electricity Consumption Forecast using LSTM')
plt.legend()
plt.show()
