import joblib
import pandas as pd
from pathlib import Path

# ==================================
# 1. 파일 경로 및 모델 불러오기
# ==================================

base_path = Path(__file__).parent

model = joblib.load(base_path / "airfare_model.pkl")

data = pd.read_csv(
    base_path / "data" / "MarketFarePredictionData.csv",
    usecols=[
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
)

# ==================================
# 2. 기능 선택
# ==================================

print("\n===== 항공권 가격 예측 프로그램 =====")
print("1. 항공권 가격 예측")
print("2. 항공권 총가격 예측")
print("3. 항공권 가격 적정성 분석")

try:
    choice = int(input("\n원하는 기능을 선택하세요 (1~3): "))

    if choice not in [1, 2, 3]:
        raise ValueError

except ValueError:
    print("\n잘못된 선택입니다.")
    exit()

# ==================================
# 3. 사용자 입력
# ==================================

try:
    origin_id = int(input("\n출발 공항 ID: "))
    dest_id = int(input("도착 공항 ID: "))

except ValueError:
    print("\n공항 ID는 숫자로 입력해 주세요.")
    exit()


# ==================================
# 4. 노선 존재 여부 확인
# ==================================

route_data = data[
    (data["OriginAirportID"] == origin_id) &
    (data["DestAirportID"] == dest_id)
]

if route_data.empty:
    print("\n해당 노선은 데이터에 존재하지 않습니다.")

    available_destinations = sorted(
        data[data["OriginAirportID"] == origin_id]
        ["DestAirportID"].unique()
    )

    if len(available_destinations) > 0:
        print(f"\n출발 공항 {origin_id}에서 이용 가능한 도착 공항:")
        print(available_destinations)
    else:
        print(f"\n출발 공항 {origin_id}에 해당하는 데이터가 없습니다.")

    exit()

continuous_features = [
    "NonStopMiles",
    "Circuity"
]

input_data = {}

# 범주형 변수: 최빈값
for col in categorical_features:
    input_data[col] = route_data[col].mode()[0]

# 연속형 변수: 중앙값
for col in continuous_features:
    input_data[col] = route_data[col].median()

# 출발 및 도착 공항 ID 추가
input_data["OriginAirportID"] = origin_id
input_data["DestAirportID"] = dest_id

# ==================================
# 5. 예측 데이터 생성
# ==================================

feature_order = [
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

new_data = pd.DataFrame([input_data])[feature_order]

# ==================================
# 6. 항공권 가격 예측
# ==================================

predicted_fare = model.predict(new_data)[0]

# ==================================
# 7. 결과 출력
# ==================================

print("\n===== 노선 정보 =====")
print(f"출발 공항 ID: {origin_id}")
print(f"도착 공항 ID: {dest_id}")
print(f"대표 항공사 ID: {input_data['Carrier']}")
print(f"평균 비행 거리: {input_data['NonStopMiles']:.2f} miles")

print("\n===== 예측 결과 =====")
print(f"예측 항공권 평균 운임: ${predicted_fare:.2f}")

print("\n※ 예측 결과는 실제 판매 가격이 아닌 데이터 기반의 추정 평균 운임입니다.")
