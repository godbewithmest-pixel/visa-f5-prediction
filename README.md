<div align="center">

# 🇰🇷 대한민국 영주권(F-5) 비자 승인 확률 예측 AI 시스템
### South Korea F-5 Visa Approval Probability Predictor

*신청자의 인적 사항, 체류 이력, 재정 능력 및 법규 준수 데이터를 분석하여 대한민국 영주자격(F-5) 승인 확률을 예측하는 머신러닝 기반 웹 애플리케이션입니다.*

[![Python](https://shields.io)](https://python.org)
[![Scikit-Learn](https://shields.io)](https://scikit-learn.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![HTML5/CSS3](https://shields.io)]()

</div>

---

## 📌 프로젝트 개요 (Project Overview)

대한민국 **영주자격(F-5 비자)**을 취득하기 위해서는 법무부 출입국·외국인정책본부에서 정한 연간 소득 요건, 보유 자산, 한국어 능력(TOPIK 및 사회통합프로그램 KIIP), 합법 체류 기간, 품행 단정(법규 준수) 등 엄격한 정량적·정성적 기준을 충족해야 합니다.

본 프로젝트는 **AI 기반 비자 심사 시뮬레이션 플랫폼**으로서 다음과 같은 기능을 제공합니다:
1. **3단계 인터랙티브 3D 웹 UI**를 통해 신청자의 인적 사항, 체류 이력, 재정 상태 및 법규 준수 데이터를 체계적으로 수집합니다.
2. 도메인 지식을 반영한 **파생 변수(Feature Engineering)**(연간 순저축액, 소득 대비 자산 비율, 언어 통합 점수)를 자동으로 산출합니다.
3. 하이퍼파라미터가 튜닝된 `RandomForestClassifier` 모델을 활용하여 **예상 승인 확률(%)**을 예측하고 맞춤형 보완 가이드를 제시합니다.

---

## ✨ 주요 기능 (Key Features)

* **🖥️ 3단계 페이지 전환형 3D 워크플로우:**
  * **1단계 – 사용자 인증 포털 (Login):** 신청자 식별 및 세션 초기화.
  * **2단계 – 4대 영역 프로필 입력 (Assessment):** *인적 사항, 체류 및 한국어 능력, 소득 및 자산 요건, 법규 준수 이력*으로 구분된 4컬럼 3D 카드 대시보드.
  * **3단계 – AI 정량 분석 리포트 (Diagnostic Report):** 예상 승인 확률(`%`), 자동 계산된 재정·언어 지표 요약 및 심사 대비 피드백 제공.
* **⚙️ 자동화된 파생 변수 생성 및 전처리:**
  * 입력된 원천 데이터를 바탕으로 핵심 파생 변수(`savings_won`, `assets_to_income_ratio`, `language_integration_score`)를 실시간 계산하고 `StandardScaler`로 정규화하여 모델에 입력합니다.
* **🧩 모듈형 아키텍처 (관심사 분리):**
  * 백엔드 ML 추론 로직(`app.py`), 3D 스타일시트(`styles.html`), HTML 컴포넌트 템플릿(`templates.html`)을 분리하여 유지보수성과 확장성을 높였습니다.

---

## 🧠 머신러닝 파이프라인 (Machine Learning Pipeline)

| 구성 요소 | 상세 내용 |
| :--- | :--- |
| **사용 알고리즘** | `RandomForestClassifier` (`n_estimators=150`, `max_depth=5`, `class_weight='balanced'`) |
| **입력 특성 (Features)** | 연령, 학력, 혼인 여부, 현재 비자(`F-2-7`, `E-9`, `F-4` 등), 체류 기간, TOPIK, KIIP, 재정, 주거 형태, 법규 위반 이력 등 **총 22개 특성** |
| **파생 변수 생성 (Feature Engineering)** | • `savings_won` (연간 순저축액) = `income_won - expense_won`<br>• `assets_to_income_ratio` (소득 대비 자산 비율) = `total_assets_won / (income_won + 1e-5)`<br>• `language_integration_score` (언어 통합 점수) = `topik + (kiip * 2)` |
| **데이터 전처리** | 9개 연속형 수치 변수에 `StandardScaler` 표준화 적용 + 범주형 변수 One-Hot Encoding 처리 |
| **모델 직렬화 (Serialization)** | `joblib`을 활용하여 모델, 스케일러 및 컬럼 스키마를 단일 번들 파일(`visa_f5_bundle.pkl`)로 패키징 |

---

## 📂 프로젝트 구조 (Project Structure)

```text
visa-f5-prediction/
├── app.py                  # 메인 Streamlit 애플리케이션 및 ML 추론 로직
├── styles.html             # 커스텀 3D 카드 UI, 그라데이션 및 타이포그래피 CSS
├── templates.html          # 헤더, 진행 바, 결과 리포트용 모듈형 HTML 템플릿
├── visa_f5_bundle.pkl      # 학습된 Random Forest 모델, 스케일러 및 피처 스키마 번들
├── requirements.txt        # 재현 가능한 실행 환경을 위한 Python 패키지 목록
└── README.md               # 프로젝트 상세 문서
```

---

## 🚀 설치 및 실행 방법 (Installation & Usage)

### 1. 저장소 복제 (Clone)
```bash
git clone https://github.com
cd visa-f5-prediction
```

### 2. 필수 패키지 설치
```bash
pip install -r requirements.txt
```

### 3. Streamlit 웹 애플리케이션 실행
```bash
streamlit run app.py
```

---

## ⚠️ 유의사항 (Disclaimer)

*본 애플리케이션은 학습 및 포트폴리오 목적으로 개발된 데이터 기반 시뮬레이션 도구입니다. 예측된 확률은 학습 데이터의 통계적 패턴을 바탕으로 산출된 참고용 지표이며, 법무부 출입국·외국인정책본부의 공식적인 법률 자문이나 실제 비자 승인을 보장하지 않습니다.*

---

<div align="center">
  <b>Developed by Grace Jung</b> · <a href="https://github.com">GitHub Portfolio</a>
</div>