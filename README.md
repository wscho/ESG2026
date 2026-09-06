# 🌍 지자체 SDG 정합성 자동평가·AI 진단 시스템

UN SDG 지표체계 + OECD SDG 지역화 원칙(1~5) 기반으로 지자체 SDG 지표의 정합성을 자동 평가하는 웹 애플리케이션입니다.

## ✨ 주요 기능

- 🤖 **다양한 임베딩 모델**: BGE-M3, E5-Large, Qwen3, OpenAI(small/large)
- 📐 **PSAI-lite**: P1·P2 중심 축소형 실용 평가 모델 `(0.6×P1 + 0.4×P2) × 5`
- 🎯 **OECD 5대 원칙 자동 평가**: P1~P5 점수 및 진단 메시지
- 📊 **SQI (참고)**: P1~P5 종합 품질지수 (게이트 페널티 적용)
- 🏅 **등급 시스템**: A/B/C/D 자동 분류 (PSAI-lite 기준)
- 🔄 **양방향 매칭**: 지자체→UN / UN→지자체
- 🎯 **3가지 비교 범위**: 목표번호 기준 / 목표번호 선택 / 전체
- 🔗 **Outer Join**: 매칭되지 않은 원소도 결과에 포함
- 🔍 **소스보기**: 전체 결과 데이터 모달 (매칭여부 필터)
- 📥 **결과 다운로드**: 엑셀 / CSV
- 💾 **임베딩 캐시**: 동일 텍스트 재계산 방지

## 🚀 실행 방법

```powershell
# 1. 가상환경 활성화
.\venv_sdg_clean\Scripts\Activate.ps1

# 2. 의존성 설치 (최초 1회)
pip install -r requirements.txt

# 3. 서버 실행
python main.py
```

브라우저에서 `http://localhost:8081` 접속

> OpenAI 임베딩 사용 시 프로젝트 루트에 `.env` 파일을 생성하고 `OPENAI_API_KEY=sk-...`를 추가하세요.

자세한 내용은 [FastAPI_실행법.md](FastAPI_실행법.md)를 참고하세요.  
기능 전체 목록은 [프로그램_기능정리.md](프로그램_기능정리.md)를 참고하세요.

## 🛠️ 기술 스택

| 구분 | 기술 |
|------|------|
| 백엔드 | Python, FastAPI, Uvicorn |
| 데이터 처리 | Pandas, NumPy, Scikit-learn |
| 임베딩 | Sentence-Transformers, OpenAI API |
| 프론트엔드 | HTML5, CSS3, Vanilla JavaScript |

## 📁 주요 파일

```
SDG2026fastapi/
├── main.py                  # FastAPI 서버
├── core/sdg_evaluator.py   # 평가 엔진 (임베딩·매칭·OECD 점수)
├── templates/index.html    # 웹 UI (4탭)
├── static/css/style.css    # 스타일
├── static/js/app.js        # 프론트엔드 로직
└── FastAPI_실행법.md       # 상세 실행 가이드
```
