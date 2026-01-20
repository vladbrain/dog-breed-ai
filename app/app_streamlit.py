import os
import streamlit as st
from PIL import Image

from model import load_model, predict

# Page config
# Basic page setup for nicer layout
st.set_page_config(
    page_title="DogBreed AI",
    page_icon="🐶",
    layout="wide"
)

# Simple CSS
# Lightweight styling to make the UI feel cleaner
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; }
      .small-muted { color: #6b7280; font-size: 0.9rem; }
      .metric-card {
        padding: 0.9rem 1rem;
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 14px;
        background: rgba(255,255,255,0.7);
      }
      .badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        font-size: 0.85rem;
        border: 1px solid rgba(0,0,0,0.12);
      }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Title ----------
st.title("🐶 DogBreed AI")
st.caption(
    "Upload a photo. The model predicts a dog breed or `not_a_dog` "
    "if it's not a dog / not confident."
)

# Model path (dev option)
# Useful if you want to switch checkpoints without restarting Streamlit
model_path = st.sidebar.text_input(
    "Model path (dev)",
    "models/best_model_finetuned_acc_0.9936.pth"
)

# Build absolute path so it works from any cwd
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, model_path)

# Sidebar controls
st.sidebar.markdown("### Settings")

# Number of predictions to display (UI-level control)
topk = st.sidebar.slider("Top-K predictions", 1, 5, 3)
st.sidebar.markdown(
    "<div class='small-muted'>Top-K shows the top N most likely classes "
    "(useful when breeds look similar).</div>",
    unsafe_allow_html=True
)

# Confidence threshold for not_a_dog logic
threshold = st.sidebar.slider("not_a_dog threshold", 0.05, 0.95, 0.45, 0.01)
st.sidebar.markdown(
    "<div class='small-muted'>If the model confidence is below this value, "
    "treat the result as <b>not_a_dog</b>.</div>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick tips")
st.sidebar.markdown("- Use a clear photo (good light, dog in frame).")
st.sidebar.markdown("- Try a non-dog image to test `not_a_dog`.")

@st.cache_resource
def get_model(path):
    # Cache by path so model reloads only if the path changes
    return load_model(path)

# Main UI
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

col_left, col_right = st.columns([1.1, 1.0], gap="large")

with col_left:
    st.subheader("Image")
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, use_container_width=True)
    else:
        st.info("Upload a JPG/PNG image to start.")

with col_right:
    st.subheader("Result")

    if not uploaded:
        st.markdown(
            "<div class='metric-card'>Waiting for an image…</div>",
            unsafe_allow_html=True
        )
    else:
        # Load model once per selected path
        try:
            model, class_names = get_model(model_path)
        except Exception as e:
            st.error(f"Can't load model: {e}")
            st.stop()

        # Action buttons
        bcol1, bcol2 = st.columns([1, 1])
        do_predict = bcol1.button("🔮 Predict", use_container_width=True)
        reset = bcol2.button("♻️ Reset", use_container_width=True)

        # Full rerun clears state and image
        if reset:
            st.rerun()

        if do_predict:
            # predict() currently returns top-1 only
            label, prob = predict(img)

            is_dog = (label != "not_a_dog")
            conf_pct = prob * 100.0

            # Apply UI-level confidence threshold
            if prob < threshold:
                is_dog = False
                label = "not_a_dog"

            # User-facing result
            if not is_dog:
                st.warning("Not a dog (or the model is not confident).")
                st.markdown(
                    f"<span class='badge'>Prediction: <b>{label}</b></span>",
                    unsafe_allow_html=True
                )
            else:
                st.success("Dog detected.")
                st.markdown(
                    f"<span class='badge'>Breed: <b>{label}</b></span>",
                    unsafe_allow_html=True
                )

            # Confidence metric
            st.markdown(
                f"""
                <div class="metric-card">
                  <b>Confidence</b><br/>
                  {conf_pct:.1f}%
                </div>
                """,
                unsafe_allow_html=True
            )

            # Placeholder Top-K (currently repeats top-1)
            st.markdown("#### Top predictions")
            st.write(f"1) {label} — {prob:.3f}")

            if topk > 1:
                st.caption(
                    "Top-K list will be fully enabled when "
                    "`predict()` returns real top-k probabilities."
                )
        else:
            st.markdown(
                "<div class='metric-card'>Click <b>Predict</b> to run inference.</div>",
                unsafe_allow_html=True
            )
