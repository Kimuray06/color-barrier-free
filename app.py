import io
import os
import numpy as np
from PIL import Image
import streamlit as st
from google import genai

# ---------------------------------------------------------
# 1. ページ設定・定数
# ---------------------------------------------------------
st.set_page_config(page_title="色バリアフリーチェック", layout="centered")

# 動作確認時にモデル名エラーが出た場合は、ここを有効なモデル名に変更します
GEMINI_MODEL = "gemini-3.8-flash"

# Machado et al. (2009) による完全2色覚（強度 1.0）の変換行列（線形RGB空間用）
MACHADO_MATRICES = {
    "protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281,  0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=np.float32),
    "deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501,  0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=np.float32),
}


# ---------------------------------------------------------
# 2. APIキーの安全な取得（Streamlit Secrets / 環境変数の両対応）
# ---------------------------------------------------------
def get_api_key() -> str | None:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


# ---------------------------------------------------------
# 3. Machado法（2009）による色覚シミュレーション関数
# ---------------------------------------------------------
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB値 [0, 1] のガンマ補正を解除し、線形RGBへ変換する。"""
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """線形RGB値 [0, 1] にガンマ補正を適用し、sRGBへ戻す。"""
    linear_clipped = np.clip(linear, 0.0, 1.0)
    return np.where(
        linear_clipped <= 0.0031308,
        12.92 * linear_clipped,
        1.055 * np.power(linear_clipped, 1.0 / 2.4) - 0.055,
    )


def apply_machado_cvd(img_linear: np.ndarray, mode: str, severity: float) -> Image.Image:
    """
    Machado et al. (2009) の2色覚行列と単位行列を強度 severity (0.0〜1.0) で
    線形補間し、色覚シミュレーション画像を生成する。
    """
    identity = np.eye(3, dtype=np.float32)
    sim_mat = (1.0 - severity) * identity + severity * MACHADO_MATRICES[mode]

    rgb_sim_linear = np.dot(img_linear, sim_mat.T)
    rgb_sim_srgb = linear_to_srgb(rgb_sim_linear)
    rgb_uint8 = np.clip(rgb_sim_srgb * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb_uint8)


@st.cache_data(show_spinner=False)
def generate_simulations(image_bytes: bytes, severity: float):
    """アップロード画像から元画像・P型・D型シミュレーション画像を生成（キャッシュ対応）。"""
    orig_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_srgb = np.asarray(orig_img, dtype=np.float32) / 255.0
    img_linear = srgb_to_linear(img_srgb)

    p_img = apply_machado_cvd(img_linear, mode="protanopia", severity=severity)
    d_img = apply_machado_cvd(img_linear, mode="deuteranopia", severity=severity)
    return orig_img, p_img, d_img


# ---------------------------------------------------------
# 4. Gemini APIによるデザイン改善アドバイス生成
# ---------------------------------------------------------
def resize_for_api(img: Image.Image, max_side: int = 1024) -> Image.Image:
    """API送信時の通信量・応答速度を安定させるため長辺を縮小する。"""
    resized = img.copy()
    resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return resized


def get_ai_advice(
    orig_img: Image.Image,
    p_img: Image.Image,
    d_img: Image.Image,
    focus_point: str,
    severity_pct: int,
) -> str:
    api_key = get_api_key()
    if not api_key:
        return (
            "APIキー（GEMINI_API_KEY）が設定されていません。"
            "Streamlit CloudのSecretsまたは環境変数を確認してください。"
        )

    prompt = (
        f"あなたはカラーユニバーサルデザイン（CUD）の専門家です。\n"
        f"添付した3枚の画像は、順に「1枚目：元画像」「2枚目：P型（1型）色覚シミュレーション（強度{severity_pct}%）」"
        f"「3枚目：D型（2型）色覚シミュレーション（強度{severity_pct}%）」です。\n"
        f"これらを比較したうえで、特に「{focus_point}」の観点からデザイナー向けの改善アドバイスを出力してください。\n\n"
        f"【出力形式】（全体で200〜300文字程度・簡潔な箇条書き）\n"
        f"1. 見分けにくくなっている箇所：P型・D型で色の区別やコントラストが落ちている具体的な部分\n"
        f"2. 具体的な改善案：明度差の調整、フチ線・模様・ラベル追加などすぐ試せる修正案を2〜3点"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                "1枚目：元画像",
                resize_for_api(orig_img),
                "2枚目：P型シミュレーション画像",
                resize_for_api(p_img),
                "3枚目：D型シミュレーション画像",
                resize_for_api(d_img),
                prompt,
            ],
        )
        return response.text
    except Exception as e:
        return f"AIアドバイスの取得中にエラーが発生しました: {e}"


# ---------------------------------------------------------
# 5. Streamlit メイン画面レイアウト
# ---------------------------------------------------------
st.title("🎨 色バリアフリーチェック")
st.write(
    "画像をアップロードして、P型・D型色覚での見え方を確認できます。"
    "シミュレーション強度を調整し、必要なときだけAIから配色改善アドバイスを取得できます。"
)

uploaded_file = st.file_uploader("チェックしたい画像を選択", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"

    # 新しい画像がアップロードされたら、前回のAIアドバイスをリセット
    if st.session_state.get("current_file_id") != file_id:
        st.session_state["current_file_id"] = file_id
        st.session_state["ai_advice"] = None
        st.session_state["ai_advice_meta"] = None

    # 強度スライダー（0%〜100%、デフォルトは完全2色覚の100%）
    severity_pct = st.slider(
        "色覚特性の強度（弱度 〜 強度）",
        min_value=0,
        max_value=100,
        value=100,
        step=10,
        format="%d%%",
        help="100%は完全2色覚（P型・D型）に相当します。数値を下げると弱度の色覚特性を擬似的に確認できます。",
    )
    severity = severity_pct / 100.0

    with st.spinner("画像をシミュレーション変換中..."):
        orig_img, p_img, d_img = generate_simulations(image_bytes, severity)

    # 3つのタブ（元画像・P型・D型）
    tab0, tab1, tab2 = st.tabs(["🖼️ 元画像", "👁️ P型シミュレーション", "👁️ D型シミュレーション"])

    with tab0:
        st.subheader("元の画像")
        st.image(orig_img, caption="アップロードされた元画像", use_container_width=True)

    with tab1:
        st.subheader(f"P型（1型：赤が見えにくい / 強度 {severity_pct}%）")
        st.image(p_img, caption=f"P型シミュレーション画像（強度 {severity_pct}%）", use_container_width=True)

    with tab2:
        st.subheader(f"D型（2型：緑が見えにくい / 強度 {severity_pct}%）")
        st.image(d_img, caption=f"D型シミュレーション画像（強度 {severity_pct}%）", use_container_width=True)

    st.divider()
    st.subheader("🤖 AIデザインアドバイス（必要なときのみ実行）")

    focus_point = st.selectbox(
        "重視するチェック観点",
        ["全体的な配色と視認性", "文字やラベルの見やすさ", "グラフ・図形の区別しやすさ"],
    )

    if st.button("✨ AIアドバイスを取得する", type="primary"):
        with st.spinner("元画像とシミュレーション結果を比較してアドバイスを生成中..."):
            advice_text = get_ai_advice(
                orig_img=orig_img,
                p_img=p_img,
                d_img=d_img,
                focus_point=focus_point,
                severity_pct=severity_pct,
            )
            st.session_state["ai_advice"] = advice_text
            st.session_state["ai_advice_meta"] = f"観点：{focus_point} ／ 強度：{severity_pct}%"

    if st.session_state.get("ai_advice"):
        meta = st.session_state.get("ai_advice_meta", "")
        st.info(f"💡 **AI改善アドバイス**（{meta}）\n\n{st.session_state['ai_advice']}")
