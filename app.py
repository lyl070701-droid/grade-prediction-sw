import joblib
import numpy as np


def load_model():
    return joblib.load("model.joblib")


def predict_score(model, hours: float) -> float:
    pred = float(model.predict([[hours]])[0])
    return float(np.clip(pred, 0.0, 100.0))


def feature_1_predict(model):
    # 세부 기능 1: 하루 공부 시간 입력 -> 예상 성적 예측
    hours = float(input("\n하루 공부 시간을 입력하세요 (예: 6): "))
    score = predict_score(model, hours)
    print(f"[기능 1] 공부 {hours}시간 기준 예상 성적은 약 {score:.1f}점이에요.")


def feature_2_needed_hours(model):
    # 세부 기능 2: 목표 성적 입력 -> 필요한 공부 시간 계산
    target = float(input("\n목표 성적을 입력하세요 (0~100, 예: 85): "))
    best_h = 0.0
    best_diff = 999999.0
    for h in np.arange(0.0, 24.5, 0.5):
        pred = predict_score(model, float(h))
        diff = abs(pred - target)
        if diff < best_diff:
            best_diff = diff
            best_h = float(h)
    print(f"[기능 2] {target}점을 목표로 하려면 하루 약 {best_h:.1f}시간 공부가 필요해요.")


def feature_3_level_check(model):
    # 세부 기능 3: 공부 시간 입력 -> 성적 수준/등급 판정
    hours = float(input("\n현재 하루 공부 시간을 입력하세요 (예: 4): "))
    score = predict_score(model, hours)
    if score >= 90:
        level = "최상위권 (A)"
    elif score >= 80:
        level = "우수권 (B)"
    elif score >= 70:
        level = "보통권 (C)"
    else:
        level = "집중 보완 필요 (D 이하)"
    print(f"[기능 3] 예상 성적 {score:.1f}점으로 '{level}' 수준이에요.")


def main():
    model = load_model()
    print("=== 학생 성적 예측 및 학습 플래너 ===")

    while True:
        print("\n1. 예상 성적 예측")
        print("2. 목표 성적 달성 필요 공부시간 계산")
        print("3. 예상 성적 등급 판정")
        print("0. 종료")

        choice = input("번호를 선택하세요: ").strip()

        if choice == "1":
            feature_1_predict(model)
        elif choice == "2":
            feature_2_needed_hours(model)
        elif choice == "3":
            feature_3_level_check(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("0, 1, 2, 3 중에서 입력해 주세요.")


if __name__ == "__main__":
    main()