# Chapter 13 Pandas EDA 퀴즈 풀이 및 Streamlit 웹앱

『Python for Data Analysis』(3판) 13장 퀴즈 5개를 pandas로 풀고, 같은 풀이를 Streamlit 웹앱으로 구현했다.

- 과목: 인공지능모델운영 (2026-2학기, 조상구 교수)
- 학생: CANLAS NICOLE · 2555039 · 빅데이터
- 웹앱: [Streamlit 링크 추가]

## 폴더 구조

```
ch13-pandas-eda/
├── app.py                  # Streamlit 웹앱 (6개 페이지)
├── requirements.txt        # 웹앱 실행에 필요한 패키지
├── .streamlit/config.toml  # 웹앱 테마 설정
├── notebooks/              # 퀴즈 1~5 풀이 노트북 (실행 결과 포함)
└── report/                 # 보고서 PDF
```

## 퀴즈 목록

| 퀴즈 | 데이터 | 노트북 |
| --- | --- | --- |
| 1 | Bitly 1.USA.gov | `notebooks/..._ch13_1_Bitly_Data_from_1_USA_gov.ipynb` |
| 2 | MovieLens 1M | `notebooks/..._ch13_2_MovieLens_1M_Dataset.ipynb` |
| 3 | US Baby Names 1880–2010 | `notebooks/..._ch13_3_US_Baby_Names_1880_2010.ipynb` |
| 4 | USDA Food Database | `notebooks/..._ch13_4_USDA_Food_Database.ipynb` |
| 5 | 2012 FEC 후원금 | `notebooks/..._ch13_5_2012_Federal_Election_Commission_Database.ipynb` |

데이터는 모두 [wesm/pydata-book](https://github.com/wesm/pydata-book) 저장소에서 직접 불러오므로 별도 데이터 파일이 필요 없다.

## 실행 방법

```bash
pip install -r requirements.txt
streamlit run app.py
```

노트북은 Jupyter 또는 Google Colab에서 위에서부터 순서대로 실행하면 된다 (인터넷 연결 필요).
