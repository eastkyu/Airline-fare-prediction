import joblib
import pandas as pd
import math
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
        "Non_Stop",
        "Average_Fare"
    ]
)

# ==================================
# 2. 사용자 입력 함수
# ==================================

def get_integer(message, minimum=None):
    while True:
        try:
            value = int(input(message))

            if minimum is not None and value < minimum:
                print(f"{minimum} 이상의 숫자를 입력해 주세요.")
                continue

            return value

        except ValueError:
            print("잘못된 입력입니다. 정수로 입력해 주세요.")


def get_float(message, minimum=None):
    while True:
        try:
            value = float(input(message))

            if not math.isfinite(value):
                print("올바른 숫자를 입력해 주세요.")
                continue

            if minimum is not None and value < minimum:
                print(f"{minimum}보다 큰 숫자를 입력해 주세요.")
                continue

            return value

        except ValueError:
            print("잘못된 입력입니다. 숫자로 입력해 주세요.")

# ==================================
# 3. 프로그램 시작
# ==================================

print("\n======================================")
print("       항공권 가격 예측 프로그램")
print("======================================")

print("\n본 프로그램은 다음 세 가지 기능을 제공합니다.")
print("1. 항공권 가격 예측")
print("2. 항공권 총가격 예측")
print("3. 항공권 가격 적정성 분석")

# ==================================
# 4. 출발 및 도착, 공항 입력
# ==================================

print("\n[기본 정보 입력]")

while True:

    origin_id = get_integer("\n출발 공항 ID: ")
    dest_id = get_integer("도착 공항 ID: ")

    # 노선 존재 여부 확인
    route_data = data[
        (data["OriginAirportID"] == origin_id) &
        (data["DestAirportID"] == dest_id)
    ]

    if not route_data.empty:
        break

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

    print("\n공항 ID를 다시 입력해 주세요.")

# ==================================
# 5. 노선별 대표 정보 추출
# ==================================

categorical_features = [
    "MktCoupons",
    "RoundTrip",
    "Carrier",
    "LCC_Comp",
    "Multi_Airport",
    "Slot",
    "Non_Stop"
]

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

# 출발 및 도착 공항 ID
input_data["OriginAirportID"] = origin_id
input_data["DestAirportID"] = dest_id

# ==================================
# 6. 예측 데이터 생성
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
# 7. 세부 기능 1: 항공권 가격 예측
# ==================================

predicted_fare = model.predict(new_data)[0]

print("\n======================================")
print("       [세부 기능 1] 항공권 가격 예측")
print("======================================")

print(f"출발 공항 ID: {origin_id}")
print(f"도착 공항 ID: {dest_id}")
print(f"대표 항공사 ID: {input_data['Carrier']}")
print(f"평균 비행 거리: {input_data['NonStopMiles']:.2f} miles")

print(f"\n1인당 예측 평균 운임: ${predicted_fare:.2f}")

# ==================================
# 8. 세부 기능 2: 항공권 총가격 예측
# ==================================

print("\n======================================")
print("       [세부 기능 2] 항공권 총가격 예측")
print("======================================")

passengers = get_integer("\n탑승 인원수를 입력하세요: ", minimum=1)

total_fare = predicted_fare * passengers

print(f"\n1인당 예상 운임: ${predicted_fare:.2f}")
print(f"탑승 인원 : {passengers}명")
print(f"예상 총 항공권 가격: ${total_fare:.2f}")

# ==================================
# 9. 세부 기능 3. 항공권 가격 적정성 분석
# ==================================

print("\n[세부 기능 3] 항공권 가격 적정성 분석")

# 전체 항공권 평균 가격
overall_average = data["Average_Fare"].mean()

# 예측 가격과 평균 가격의 차이
difference = predicted_fare - overall_average

# 평균 대비 차이 비율
overall_percentage = (difference / overall_average) * 100

print(f"\n예측 항공권 가격: ${predicted_fare:.2f}")
print(f"전체 평균 항공권 가격: ${overall_average:.2f}")
print(f"평균 대비 가격 차이: ${difference:.2f} ({percentage:+.2f}%)")

# 가격 적정성 분석
if percentage < -10:
    price_result = "전체 평균보다 10% 이상 저렴합니다."
elif percentage > 10:
    price_result = "전체 평균보다 10% 이상 비쌉니다."
else:
    price_result = "전체 평균과 비슷한 가격 수준입니다."

print(f"\n가격 적정성: {price_result}")

# ==================================
# 10. 최종 결과 종합
# ==================================

print("\n======================================")
print("              최종 분석 결과")
print("======================================")

print(f"출발 공항 ID: {origin_id}")
print(f"도착 공항 ID: {dest_id}")
print(f"평균 비행 거리: {input_data['NonStopMiles']:.2f} miles")

print("\n[항공권 가격 예측]")
print(f"예상 항공권 가격: ${predicted_fare:.2f}")

print("\n[항공권 총가격 예측]")
print(f"탑승 인원: {passengers}명")
print(f"예상 총가격: ${total_fare:.2f}")

print("\n[항공권 가격 적정성 분석]")
print(f"전체 평균 항공권 가격: ${overall_average:.2f}")
print(f"평균 대비 가격 차이: {percentage:+.2f}%")
print(f"가격 적정성: {price_result}")
