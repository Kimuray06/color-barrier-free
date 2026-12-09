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
# 2. Gemini APIの初期化
# ---------------------------------------------------------
if "GEMINI_API_KEY" not in os.environ:
    os.environ["GEMINI_API_KEY"] = "DUMMY_KEY"  # ダミー文字に変更

client = genai.Client()

# ---------------------------------------------------------
# 3. Machadoのシミュレーション関数
# ---------------------------------------------------------
def simulate_cvd(img_np, mode='deuteranopia'):
    rgb2lms = np.array([
        [17.8824, 43.5161, 4.11935],
        [3.45565, 27.1554, 3.86714],
        [0.0299566, 0.184309, 1.46709]
    ])
    lms2rgb = np.linalg.inv(rgb2lms)
    
    if mode == 'protanopia':  # P型
        sim_mat = np.array([
            [0, 2.02344, -2.52581],
            [0, 1, 0],
            [0, 0, 1]
        ])
    else:  # D型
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
# 4. Gemini APIからアドバイスを取得する関数
# ---------------------------------------------------------
def get_ai_advice(image_pil, focus_point="全体的な配色と視認性"):
    prompt = (
        f"この画像について、P型・D型色覚の人にとって見づらい配色の有無と、"
        f"「{focus_point}」を意識したデザイナー向けの具体的な改善アドバイス"
        f"（フチ線や明度調整など）を100文字程度で出力してください。"
    )
    try:
        response = client.models.generate_content(
            model='gemini-3.8-flash',
            contents=[image_pil, prompt]
        )
        return response.text
    except Exception as e:
        return f"AIアドバイスの取得中にエラーが発生しました: {e}"

# ---------------------------------------------------------
# 5. Streamlit メイン画面レイアウト
# ---------------------------------------------------------
st.title("🎨 色バリアフリーチェック")
st.write("画像をアップロードして、色覚ごとの見え方を確認できます。必要なときだけAIアドバイスを取得できます。")

uploaded_file = st.file_uploader("チェックしたい画像を選択", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # 新しい画像がアップロードされたら、前回のAIアドバイスをクリア
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("current_file_id") != file_id:
        st.session_state["current_file_id"] = file_id
        st.session_state["ai_advice"] = None

    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    
    with st.spinner("画像をシミュレーション変換中..."):
        p_img_np = simulate_cvd(img_np, mode='protanopia')
        d_img_np = simulate_cvd(img_np, mode='deuteranopia')
        
        p_img = Image.fromarray(p_img_np)
        d_img = Image.fromarray(d_img_np)
    
    # 3つのタブ（元画像・P型・D型）を作成
    tab0, tab1, tab2 = st.tabs(["🖼️ 元画像", "👁️ P型シミュレーション", "👁️ D型シミュレーション"])
    
    with tab0:
        st.subheader("元の画像")
        st.image(image, caption="アップロードされた元画像", use_container_width=True)

    with tab1:
        st.subheader("P型（赤が見えにくい）")
        st.image(p_img, caption="P型シミュレーション画像", use_container_width=True)

    with tab2:
        st.subheader("D型（緑が見えにくい）")
        st.image(d_img, caption="D型シミュレーション画像", use_container_width=True)

    st.divider()
    st.subheader("🤖 AIデザインアドバイス（必要なときのみ実行）")

    focus_point = st.selectbox(
        "重視するチェック観点",
        ["全体的な配色と視認性", "文字やラベルの見やすさ", "グラフ・図形の区別しやすさ"]
    )

    if st.button("✨ AIアドバイスを取得する", type="primary"):
        with st.spinner("AIアドバイスを生成中..."):
            st.session_state["ai_advice"] = get_ai_advice(image, focus_point=focus_point)

    if st.session_state.get("ai_advice"):
        st.info(f"💡 **AI改善アドバイス**\n\n{st.session_state['ai_advice']}")
