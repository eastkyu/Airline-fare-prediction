import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 데이터 불러오기
file_path = Path(__file__).parent / "data" / "MarketFarePredictionData.csv"
df = pd.read_csv(file_path)

# 입력 변수와 예측 대상 설정
features = [
    "OriginAirportID",
    "DestAirportID",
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

X = df[features]
y = df["Average_Fare"]

# 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 모델 생성
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

# 모델 학습
print("모델 학습을 시작합니다...")
model.fit(X_train, y_train)

# 가격 예측
predictions = model.predict(X_test)

# 모델 성능 평가
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n===== 모델 성능 평가 =====")
print(f"MAE: {mae:.2f} USD")
print(f"RMSE: {rmse:.2f} USD")
print(f"R²: {r2:.4f}")

# 모델 저장
save_path = Path(__file__).parent / "airfare_model.pkl"
joblib.dump(model, save_path)

print("\n모델 저장 완료:", save_path)