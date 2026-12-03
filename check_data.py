import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path(__file__).parent / "data" / "MarketFarePredictionData.csv"

# 데이터 불러오기
df = pd.read_csv(file_path)

# 평균 운임 분포 확인
plt.figure(figsize=(10, 5))
plt.hist(df["Average_Fare"], bins=50)

plt.title("Distribution of Average Airfare")
plt.xlabel("Average Fare (USD)")
plt.ylabel("Frequency")

plt.show()