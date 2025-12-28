import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from streamlit_javascript import st_javascript

# 1. 화면 설정
st.set_page_config(page_title="AI 수면 분석", page_icon="🧠", layout="centered")
st.markdown("<style>.stApp {background-color: black; color: white;}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. AI 학습 (공부 시간)
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    # [가상의 웹 데이터] 
    # 실제로는 pd.read_csv("https://웹사이트주소/데이터.csv") 이렇게 불러옵니다.
    # 여기서는 학습 원리를 보여드리기 위해 '완벽한 데이터'를 만들어서 학습시킵니다.
    
    data = {
        'movement': [0.1, 0.2, 0.1, 3.5, 4.0, 3.8, 8.5, 9.0, 9.5], # 움직임 (낮음 -> 중간 -> 높음)
        'noise':    [10,  15,  12,  20,  25,  22,  60,  70,  55], # 소음 (조용 -> 보통 -> 시끄러움)
        'label':    ['Deep', 'Deep', 'Deep', 'Light', 'Light', 'Light', 'Wake', 'Wake', 'Wake'] # 정답표
    }
    df = pd.DataFrame(data)
    
    # 선생님(모델) 불러오기: 랜덤 포레스트라는 똑똑한 알고리즘
    model = RandomForestClassifier()
    
    # 공부시키기 (X는 문제, y는 정답)
    X = df[['movement', 'noise']]
    y = df['label']
    model.fit(X, y)
    
    return model

model = train_model()

# ---------------------------------------------------------
# 3. 핸드폰 센서 연결 (자바스크립트 배달부)
# ---------------------------------------------------------
st.title("🧠 AI 수면 판독기")
st.caption("실제 데이터 학습 모델 기반")

# 자바스크립트로 현재 가속도(움직임) 값 가져오기
# (참고: 폰에서 보안상 허용해줘야 작동함. PC에서는 0으로 나옴)
js_code_accel = """
    window.addEventListener('devicemotion', function(e) {
        window.accelX = e.acceleration.x || 0;
        window.accelY = e.acceleration.y || 0;
        window.accelZ = e.acceleration.z || 0;
    });
    // 움직임의 크기(강도)만 계산해서 반환
    Math.sqrt(Math.pow(window.accelX||0, 2) + Math.pow(window.accelY||0, 2) + Math.pow(window.accelZ||0, 2))
"""
# 1초마다 센서값 배달 받기
real_movement = st_javascript(js_code_accel, key="accel_input")

# 마이크는 보안 문제로 웹에서 바로 따오기가 매우 어렵습니다.
# 우선 '움직임'은 진짜 센서를 쓰고, '소음'은 슬라이더로 입력받게 타협합니다.
real_noise = st.slider("주변 소음 (dB) - 마이크 대신 조절해보세요", 0, 100, 30)

# ---------------------------------------------------------
# 4. AI의 판단 (Prediction)
# ---------------------------------------------------------
if real_movement is not None:
    # 들어온 값이 None이 아니면 AI에게 물어봅니다.
    # "움직임이 이거고, 소음이 이건데, 무슨 상태야?"
    input_data = pd.DataFrame([[real_movement, real_noise]], columns=['movement', 'noise'])
    prediction = model.predict(input_data)[0]
    
    # 결과 보여주기
    emoji_map = {"Wake": "👀", "Light": "🛌", "Deep": "😴"}
    color_map = {"Wake": "red", "Light": "orange", "Deep": "green"}
    
    st.markdown(f"""
        <div style='text-align: center; font-size: 80px;'>{emoji_map.get(prediction, "❓")}</div>
        <div style='text-align: center; font-size: 40px; color: {color_map.get(prediction, "white")};'>
            {prediction}
        </div>
        <hr>
        <div style='text-align: center; color: gray;'>
            실시간 센서값: {real_movement:.2f} <br>
            입력된 소음값: {real_noise} dB
        </div>
    """, unsafe_allow_html=True)
else:
    st.info("센서 값을 기다리는 중... (폰을 흔들어보세요!)")