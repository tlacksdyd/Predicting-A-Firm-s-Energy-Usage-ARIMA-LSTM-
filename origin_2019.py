import pandas as pd
import matplotlib.pyplot as plt

# CSV 파일 불러오기
file_path = 'processed_2019.csv'
df = pd.read_csv(file_path, encoding = 'euc-kr')

# 'Date'와 'Time' 열을 합쳐서 datetime 형식으로 변환
df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d.%m.%Y %H:%M')

# 'Datetime'을 인덱스로 설정
df.set_index('Datetime', inplace=True)

# 그래프 그리기
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['power(MWh)'], color='blue', linestyle='-')
plt.title('power usage for 6 months in 2019')
plt.xlabel('Date and Time')
plt.ylabel('power usage')
plt.xticks(rotation=45)
plt.grid(True)
plt.show()
