import pandas as pd
from pathlib import Path

base_path = Path(__file__).parent / "data"

df = pd.read_csv(
    base_path / "T_MASTER_CORD.csv",
    low_memory=False
)

print("===== 최신 공항 데이터 =====")

latest = df[df["AIRPORT_IS_LATEST"] == 1]

print("최신 공항 개수:", len(latest))

print("\n===== 공항 ID와 공항 코드 예시 =====")

print(
    latest[
        [
            "AIRPORT_ID",
            "AIRPORT",
            "DISPLAY_AIRPORT_NAME",
            "CITY_MARKET_ID",
            "DISPLAY_CITY_MARKET_NAME_FULL"
        ]
    ].head(20).to_string(index=False)
)
