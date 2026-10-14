import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from google import genai

# ---------------------------------------------------------
# 1. ページ設定
# ---------------------------------------------------------
st.set_page_config(page_title="色バリアフリーチェック", layout="centered")



# ---------------------------------------------------------
# 3. Gemini APIの初期化
# ---------------------------------------------------------
if "GEMINI_API_KEY" not in os.environ:
    os.environ["GEMINI_API_KEY"] = "DUMMY_KEY" # ダミー文字に変更

client = genai.Client()

# ---------------------------------------------------------
# 4. Machadoのシミュレーション関数
# ---------------------------------------------------------
def simulate_cvd(img_np, mode='deuteranopia'):
    rgb2lms = np.array([
        [17.8824, 43.5161, 4.11935],
        [3.45565, 27.1554, 3.86714],
        [0.0299566, 0.184309, 1.46709]
    ])
    lms2rgb = np.linalg.inv(rgb2lms)
    
    if mode == 'protanopia': # P型
        sim_mat = np.array([
            [0, 2.02344, -2.52581],
            [0, 1, 0],
            [0, 0, 1]
        ])
    else: # D型
        sim_mat = np.array([
            [1, 0, 0],
            [0.494207, 0, 1.24827],
            [0, 0, 1]
        ])
        
    img_float = img_np.astype(np.float32) / 255.0
    lms = np.dot(img_float, rgb2lms.T)
    lms_sim = np.dot(lms, sim_mat.T)
    rgb_sim = np.dot(lms_sim, lms2rgb.T)
    
    rgb_sim = np.clip(rgb_sim, 0, 1)
    return (rgb_sim * 255).astype(np.uint8)

# ---------------------------------------------------------
# 5. Gemini APIからアドバイスを取得する関数
# ---------------------------------------------------------
def get_ai_advice(image_pil):
    prompt = "この画像について、P型・D型色覚の人にとって見づらい配色の有無と、デザイナー向けの具体的な改善アドバイス（フチ線や明度調整など）を100文字程度で出力してください。"
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[image_pil, prompt]
        )
        return response.text
    except Exception as e:
        return f"AIアドバイスの取得中にエラーが発生しました: {e}"

# ---------------------------------------------------------
# 6. Streamlit メイン画面レイアウト
# ---------------------------------------------------------
st.title("🎨 色バリアフリーチェック")
st.write("画像をアップロードして、色覚ごとの見え方とAIアドバイスを確認できます。")

uploaded_file = st.file_uploader("チェックしたい画像を選択", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    
    with st.spinner("画像をシミュレーション変換中..."):
        p_img_np = simulate_cvd(img_np, mode='protanopia')
        d_img_np = simulate_cvd(img_np, mode='deuteranopia')
        
        p_img = Image.fromarray(p_img_np)
        d_img = Image.fromarray(d_img_np)
    
    with st.spinner("AIアドバイスを生成中..."):
        ai_advice = get_ai_advice(image)
    
    # 3つのタブ（元画像・P型・D型）を作成
    tab0, tab1, tab2 = st.tabs(["🖼️ 元画像", "👁️ P型シミュレーション", "👁️ D型シミュレーション"])
    
    with tab0:
        st.subheader("元の画像")
        st.image(image, caption="アップロードされた元画像", use_container_width=True)

    with tab1:
        st.subheader("P型（赤が見えにくい）")
        st.image(p_img, caption="P型シミュレーション画像", use_container_width=True)
        st.info(f"💡 **AI改善アドバイス**\n\n{ai_advice}")

    with tab2:
        st.subheader("D型（緑が見えにくい）")
        st.image(d_img, caption="D型シミュレーション画像", use_container_width=True)
        st.info(f"💡 **AI改善アドバイス**\n\n{ai_advice}")
