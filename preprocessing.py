import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 데이터 불러오기
file_path = Path(__file__).parent / "data" / "MarketFarePredictionData.csv"
df = pd.read_csv(file_path)

# 예측 대상 설정
target = "Average_Fare"

# 사용할 입력 변수 설정
features = [
    "MktCoupons",
    "NonStopMiles",
    "RoundTrip",
    "Carrier",
    "LCC_Comp",
    "Multi_Airport",
    "Circuity",
    "Slot",
    "Non_Stop"
]

# 입력 데이터와 정답 데이터 분리
X = df[features]
y = df[target]

# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 데이터 크기 확인
print("===== 데이터 분리 결과 =====")
print("전체 데이터:", len(df))
print("학습 데이터:", len(X_train))
print("테스트 데이터:", len(X_test))
print("사용 변수:", features)