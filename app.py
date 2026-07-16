"""
app.py
──────
Streamlit front-end for the Cats vs Dogs SVM Classifier.

Workflow
--------
1. On launch, check whether models/svm_model.pkl exists.
   YES → load it and open the Prediction Dashboard.
   NO  → show the Dataset Setup Wizard.

2. Setup Wizard
   a. Auto-detect dataset (config.json → common paths).
   b. If not found → show Folder Browser + Download link.
   c. Show dataset stats.
   d. User clicks "Train Model" → generator drives the progress bar.
   e. Model saved → app auto-reloads into Dashboard.

3. Sidebar "⚙️ Settings" expander includes "Retrain Model" button.
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os
import time

# ── Third-party ───────────────────────────────────────────────────────────────
import streamlit as st
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Project modules ───────────────────────────────────────────────────────────
from config   import BASE_DIR
from dataset_manager import (
    find_dataset,
    validate_dataset_path,
    save_dataset_path,
)
from model_trainer import train_svm, get_last_result
from model_loader  import model_exists, load_model, load_metrics, delete_model
from predict       import predict

# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Cats vs Dogs Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — dark glassmorphism theme
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    font-family: 'Inter', 'Segoe UI', sans-serif;
    color: #e0eaf5;
}

/* ── Glass cards ── */
.glass-card {
    background: rgba(255,255,255,0.07);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.15);
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}

/* ── Headings ── */
h1, h2, h3, h4 { color: #e0eaf5 !important; font-weight: 700; }

/* ── Metric value ── */
.metric-value { font-size: 2rem; font-weight: 800; color: #00d2ff; }
.metric-label { font-size: 0.9rem; color: #90b4ce; letter-spacing: .04em; }

/* ── Buttons ── */
div.stButton > button {
    background: linear-gradient(135deg, #4a00e0, #8e2de2);
    color: #fff;
    border: none;
    border-radius: 30px;
    padding: 10px 28px;
    font-weight: 700;
    font-size: 0.95rem;
    box-shadow: 0 6px 20px rgba(142,45,226,.35);
    transition: all .25s ease;
}
div.stButton > button:hover {
    background: linear-gradient(135deg, #8e2de2, #4a00e0);
    box-shadow: 0 12px 28px rgba(142,45,226,.55);
    transform: translateY(-2px);
}
div.stButton > button:disabled {
    background: rgba(255,255,255,0.12) !important;
    color: rgba(255,255,255,0.35) !important;
    box-shadow: none !important;
    transform: none !important;
    cursor: not-allowed !important;
}

/* ── Alert boxes ── */
.alert-success {
    background: rgba(34,197,94,.15);
    border: 1px solid rgba(34,197,94,.5);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #bbf7d0;
}
.alert-warning {
    background: rgba(234,179,8,.12);
    border: 1px solid rgba(234,179,8,.45);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #fef08a;
}
.alert-error {
    background: rgba(239,68,68,.13);
    border: 1px solid rgba(239,68,68,.45);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #fecaca;
}
.alert-info {
    background: rgba(0,210,255,.10);
    border: 1px solid rgba(0,210,255,.35);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    color: #bae6fd;
}

/* ── Dataset stat pill ── */
.stat-pill {
    display: inline-block;
    background: rgba(0,210,255,.12);
    border: 1px solid rgba(0,210,255,.3);
    border-radius: 20px;
    padding: 5px 16px;
    font-size: .85rem;
    margin: 4px;
    color: #7dd3fc;
}

/* ── Folder browser ── */
.browser-box {
    background: rgba(255,255,255,.04);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 10px;
    padding: 12px 16px;
    font-family: monospace;
    font-size: .85rem;
    color: #94a3b8;
    word-break: break-all;
    margin-bottom: 10px;
}

/* ── Footer ── */
.footer {
    position: fixed; left:0; bottom:0; width:100%;
    background: rgba(15,32,39,.85);
    color: rgba(255,255,255,.55);
    text-align: center;
    padding: 8px;
    font-size: .78rem;
    backdrop-filter: blur(6px);
    z-index: 1000;
}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _alert(kind: str, text: str):
    st.markdown(f"<div class='alert-{kind}'>{text}</div>", unsafe_allow_html=True)


def _dataset_stats_card(val: dict):
    classes_detail = " &nbsp;|&nbsp; ".join(
        f"<b>{cls}</b>: {cnt} imgs"
        for cls, cnt in val.get("classes_info", {}).items()
    )
    pills = "".join([
        f"<span class='stat-pill'>🗂️ {len(val['classes'])} Classes</span>",
        f"<span class='stat-pill'>🖼️ {val['total_images']} Images</span>",
        f"<span class='stat-pill'>💾 {val['size_human']}</span>",
        f"<span class='stat-pill'>✅ Valid</span>",
    ])
    st.markdown(f"""
    <div class='glass-card' style='border-color:rgba(34,197,94,.4);'>
        <h4 style='color:#bbf7d0;margin-top:0;'>📊 Dataset Information</h4>
        <div style='margin-bottom:10px;'>{pills}</div>
        <div style='color:#94a3b8;font-size:.85rem;'>{classes_detail}</div>
        <div style='color:#64748b;font-size:.78rem;margin-top:6px;'>
            📁 Path: <code style='color:#7dd3fc;'>{val['path']}</code>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _metrics_card(m: dict):
    cols = st.columns(4)
    items = [
        ("🎯 Accuracy",  m["accuracy"]),
        ("⚡ Precision", m["precision"]),
        ("🔁 Recall",    m["recall"]),
        ("🏆 F1 Score",  m["f1"]),
    ]
    for col, (label, value) in zip(cols, items):
        col.markdown(
            f"<div class='text-center'>"
            f"<div class='metric-value'>{value*100:.2f}%</div>"
            f"<div class='metric-label'>{label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# FOLDER BROWSER WIDGET
# ═════════════════════════════════════════════════════════════════════════════

def _folder_browser():
    """Interactive folder navigator that sets st.session_state.selected_dataset_path."""
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("##### 📂 Browse for Dataset Folder")
    st.caption("Navigate your filesystem and click **Select This Folder** when you're inside the dataset root.")

    # Init browse path
    if "browse_path" not in st.session_state:
        st.session_state.browse_path = BASE_DIR

    current = st.session_state.browse_path

    # Current path display
    st.markdown(
        f"<div class='browser-box'>📁 {current}</div>",
        unsafe_allow_html=True,
    )

    # Go Up
    parent = os.path.dirname(current)
    c1, c2 = st.columns([1, 3])
    with c1:
        if st.button("⬆ Up", key="browser_up", help="Go to parent directory"):
            if parent != current:          # guard at filesystem root
                st.session_state.browse_path = parent
                st.rerun()

    # List subdirectories
    try:
        subdirs = sorted([
            e for e in os.listdir(current)
            if os.path.isdir(os.path.join(current, e)) and not e.startswith(".")
        ])
    except (PermissionError, OSError) as exc:
        _alert("error", f"🔒 Cannot read directory: {exc}")
        subdirs = []

    if subdirs:
        chosen = st.selectbox(
            "Subdirectories",
            ["── open a subfolder ──"] + subdirs,
            key="browser_sub",
            label_visibility="collapsed",
        )
        if chosen != "── open a subfolder ──":
            st.session_state.browse_path = os.path.join(current, chosen)
            st.rerun()
    else:
        st.caption("_(no subdirectories)_")

    # Select button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🎯  Select This Folder as Dataset Root", key="browser_select"):
        st.session_state.selected_dataset_path = current
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# SETUP WIZARD
# ═════════════════════════════════════════════════════════════════════════════

def show_setup_wizard():
    st.markdown("""
    <div class='glass-card'>
        <h2 class='text-center'>🧙 Dataset Setup Wizard</h2>
        <p class='text-center' style='color:#94a3b8;'>
            Let's locate your dataset and train the SVM model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Auto-detection ────────────────────────────────────────────────────────
    with st.spinner("🔍 Scanning for dataset …"):
        auto = find_dataset()

    # ── Resolution: user pick overrides auto ──────────────────────────────────
    if "selected_dataset_path" in st.session_state:
        val = validate_dataset_path(st.session_state.selected_dataset_path)
    elif auto:
        val = auto
    else:
        val = {"valid": False, "status": "Dataset not found on your computer.", "error": "NOT_FOUND"}

    # ── Status display ────────────────────────────────────────────────────────
    if val["valid"]:
        _alert("success", f"✅ <b>Dataset detected!</b>")
        _dataset_stats_card(val)
        # Persist
        save_dataset_path(val["path"])
    else:
        _alert("warning", f"⚠️ <b>Dataset not found.</b> {val['status']}")

    # ── Folder browser toggle ─────────────────────────────────────────────────
    with st.expander("📂 Browse for Dataset Folder", expanded=not val["valid"]):
        _folder_browser()

    # ── Download link ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center;margin:10px 0 20px;'>
        <a href="https://www.kaggle.com/c/dogs-vs-cats/data" target="_blank"
           style="text-decoration:none;">
            <div style="display:inline-block;background:linear-gradient(135deg,#4a00e0,#8e2de2);
                        color:white;padding:10px 28px;border-radius:30px;font-weight:700;
                        box-shadow:0 6px 20px rgba(142,45,226,.35);">
                📥 Download Sample Dataset (Kaggle)
            </div>
        </a>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Training section ──────────────────────────────────────────────────────
    if val["valid"]:
        st.markdown("#### 🚀 Ready to Train")
        st.caption(
            f"SVM (RBF kernel) will be trained on up to 500 images per class. "
            f"Expected time: 1–3 minutes depending on dataset size."
        )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        clicked = st.button(
            "🚀  Train Model",
            disabled=not val["valid"],
            key="train_btn",
        )

    if clicked and val["valid"]:
        _run_training(val)


def _run_training(dataset_info: dict):
    """Drive the training generator and render live progress."""
    st.markdown("#### ⚙️ Training in Progress")
    progress_bar  = st.progress(0)
    status_text   = st.empty()
    log_expander  = st.expander("📋 Live Training Logs", expanded=False)
    log_box       = log_expander.empty()
    logs: list[str] = []

    t_start = time.time()

    try:
        for pct, status_msg, log_line in train_svm(dataset_info):
            progress_bar.progress(pct)
            elapsed = time.time() - t_start
            status_text.markdown(
                f"**{status_msg}** &nbsp; `{elapsed:.1f}s elapsed`"
            )
            if log_line:
                logs.append(log_line)
                log_box.text("\n".join(logs[-20:]))   # show last 20 lines

    except FileNotFoundError as exc:
        _alert("error", f"❌ <b>File not found:</b> {exc}")
        st.stop()
    except PermissionError as exc:
        _alert("error", f"🔒 <b>Permission denied:</b> {exc}")
        st.stop()
    except ValueError as exc:
        _alert("error", f"⚠️ <b>Invalid dataset:</b> {exc}")
        st.stop()
    except RuntimeError as exc:
        _alert("error", f"💥 <b>Training failed:</b> {exc}<br><br>"
               "This usually means the dataset contains corrupt or unreadable "
               "image files, or one of the required classes is missing.")
        st.stop()
    except Exception as exc:
        _alert("error", f"❌ <b>Unexpected error:</b> {exc}")
        st.stop()

    # ── Results ───────────────────────────────────────────────────────────────
    metrics = get_last_result()
    if metrics:
        st.success("✅ Training complete! Model saved to `models/svm_model.pkl`.")
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 📊 Training Results")
        _metrics_card(metrics)
        st.markdown("</div>", unsafe_allow_html=True)

        time.sleep(1.5)
        st.rerun()
    else:
        _alert("error", "Training finished but no results were recorded. Please try again.")


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

def render_sidebar(metrics):
    st.sidebar.markdown("## 🐾 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🏠 Home", "🔍 Predict", "📊 Dashboard"],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info(
        "SVM-based image classifier that distinguishes **Cats** from **Dogs**.\n\n"
        "Algorithm: Support Vector Machine (RBF kernel)\n\n"
        "Dataset: Kaggle Dogs vs Cats"
    )

    if metrics:
        st.sidebar.divider()
        st.sidebar.markdown("### 📈 Model Summary")
        st.sidebar.metric("Accuracy",  f"{metrics['accuracy']*100:.2f}%")
        st.sidebar.metric("F1 Score",  f"{metrics['f1']*100:.2f}%")
        st.sidebar.metric("Train set", f"{metrics['train_size']} images")
        st.sidebar.metric("Test set",  f"{metrics['test_size']} images")

    # Retrain button
    st.sidebar.divider()
    with st.sidebar.expander("⚙️ Settings"):
        st.caption("Delete the saved model and restart setup to retrain.")
        if st.button("🔄  Retrain Model", key="retrain_btn"):
            if delete_model():
                st.session_state.pop("selected_dataset_path", None)
                st.session_state.pop("browse_path", None)
                st.success("Model deleted. Refreshing …")
                time.sleep(1)
                st.rerun()
            else:
                st.error("Could not delete model files. Check file permissions.")

    return page


# ═════════════════════════════════════════════════════════════════════════════
# MAIN PAGES
# ═════════════════════════════════════════════════════════════════════════════

def page_home():
    st.markdown("<h1 class='text-center'>🐾 Cats vs Dogs Classifier</h1>", unsafe_allow_html=True)
    st.markdown(
        "<h4 class='text-center' style='color:#94a3b8;'>Upload an image and let the SVM model tell you if it's a Cat or a Dog.</h4>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class='glass-card'>
            <h3>📖 Project Overview</h3>
            <p>A machine-learning web application demonstrating computer vision with classical ML.</p>
            <ul>
                <li><b>Objective:</b> Binary classification — Cat or Dog.</li>
                <li><b>Algorithm:</b> Support Vector Machine (RBF kernel).</li>
                <li><b>Dataset:</b> Kaggle Dogs vs Cats.</li>
                <li><b>Pre-processing:</b> Resize → RGB → Flatten → Normalise.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class='glass-card'>
            <h3>⚙️ How It Works</h3>
            <ol>
                <li><b>Dataset Setup:</b> Auto-detect or browse to your image folder.</li>
                <li><b>Training:</b> Images are resized to 64×64, flattened, and used to fit an SVM.</li>
                <li><b>Prediction:</b> Upload any cat or dog photo to get an instant result.</li>
                <li><b>Dashboard:</b> View accuracy, confusion matrix, and performance charts.</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)


def page_predict(model):
    st.markdown("<h1 class='text-center'>🔍 Predict</h1>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("<div class='glass-card'><h3>📤 Upload Image</h3>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Choose a cat or dog image …",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded:
            try:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Uploaded Image", use_column_width=True)
            except Exception as exc:
                _alert("error", f"❌ Could not open image: {exc}")
                return

    with col_right:
        if not uploaded:
            _alert("info", "👆 Please upload an image on the left to get started.")
            return

        st.markdown("<div class='glass-card'><h3>✨ Prediction Result</h3>", unsafe_allow_html=True)

        if st.button("🔮  Run Prediction", key="predict_btn"):
            with st.spinner("Analysing image …"):
                t0 = time.time()
                try:
                    img_array = np.array(image)
                    label, confidence = predict(img_array, model)
                    elapsed = time.time() - t0
                except Exception as exc:
                    _alert("error", f"❌ Prediction error: {exc}")
                    st.markdown("</div>", unsafe_allow_html=True)
                    return

            icon = "🐱" if label.lower() == "cat" else "🐶"
            colour = "#99ccff" if label.lower() == "cat" else "#ff9999"

            st.markdown(
                f"<h2 class='text-center' style='color:{colour};'>"
                f"{icon} {label}</h2>",
                unsafe_allow_html=True,
            )

            conf_colour = "#22c55e" if confidence >= 70 else "#f59e0b" if confidence >= 50 else "#ef4444"
            st.markdown(
                f"<h3 class='text-center' style='color:{conf_colour};'>"
                f"Confidence: {confidence:.1f}%</h3>",
                unsafe_allow_html=True,
            )
            st.caption(f"⏱️ Inference time: {elapsed*1000:.1f} ms")

            # Confidence bar
            st.progress(int(confidence))

        st.markdown("</div>", unsafe_allow_html=True)


def page_dashboard(metrics):
    st.markdown("<h1 class='text-center'>📊 Model Dashboard</h1>", unsafe_allow_html=True)

    if not metrics:
        _alert("warning", "⚠️ No metrics available. Please retrain the model.")
        return

    # ── Top metrics ──────────────────────────────────────────────────────────
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("#### Performance Metrics")
    _metrics_card(metrics)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Dataset info ──────────────────────────────────────────────────────────
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("#### Dataset Statistics")
    d1, d2, d3 = st.columns(3)
    d1.metric("Training Images", metrics["train_size"])
    d2.metric("Test Images",     metrics["test_size"])
    d3.metric("Training Time",   f"{metrics.get('training_time_s', '--')}s")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("#### Visualisations")

    v1, v2 = st.columns(2)

    classes = metrics.get("classes", ["Cat", "Dog"])
    cm_data = metrics.get("confusion_matrix", [[0, 0], [0, 0]])

    with v1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("none")
        ax.set_facecolor("none")
        sns.heatmap(
            cm_data, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes,
            ax=ax, linewidths=0.5,
        )
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual",    color="white")
        ax.tick_params(colors="white")
        plt.title("Confusion Matrix", color="white", pad=12)
        st.pyplot(fig)
        plt.close(fig)

    with v2:
        st.subheader("Metrics Bar Chart")
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        fig2.patch.set_facecolor("none")
        ax2.set_facecolor("none")
        names  = ["Accuracy", "Precision", "Recall", "F1 Score"]
        values = [metrics["accuracy"], metrics["precision"],
                  metrics["recall"],  metrics["f1"]]
        bars = ax2.bar(names, values,
                       color=["#00d2ff", "#8e2de2", "#4a00e0", "#0ea5e9"],
                       edgecolor="none", width=0.5)
        ax2.set_ylim(0, 1.15)
        for bar, v in zip(bars, values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{v:.2f}",
                ha="center", color="white", fontweight="bold",
            )
        ax2.tick_params(colors="white")
        for spine in ax2.spines.values():
            spine.set_color((1.0, 1.0, 1.0, 0.15))
        plt.title("Performance Metrics", color="white", pad=12)
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("</div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

def main():
    # ── Gate: model missing → Setup Wizard ───────────────────────────────────
    if not model_exists():
        show_setup_wizard()
        st.markdown(
            "<div class='footer'>🐾 Cats vs Dogs Classifier | PRODIGY_ML_03</div>",
            unsafe_allow_html=True,
        )
        return  # stop here; rest of main() is for the dashboard

    # ── Load model & metrics ──────────────────────────────────────────────────
    try:
        model = load_model()
    except (FileNotFoundError, RuntimeError) as exc:
        _alert("error", f"❌ <b>Cannot load model:</b> {exc}")
        st.stop()
        return

    metrics = load_metrics()

    # ── Sidebar & routing ─────────────────────────────────────────────────────
    page = render_sidebar(metrics)

    if page == "🏠 Home":
        page_home()
    elif page == "🔍 Predict":
        page_predict(model)
    elif page == "📊 Dashboard":
        page_dashboard(metrics)

    st.markdown(
        "<div class='footer'>🐾 Cats vs Dogs Classifier | PRODIGY_ML_03</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__" or True:
    main()
