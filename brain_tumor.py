import hashlib
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from supabase import Client, create_client
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
import tensorflow as tf
import json
###################################################################

ARTIFACTS_DIR = Path(r"C:\ml\mfp\artifacts")

st.set_page_config(page_title="Brain Tumor MRI Preprocessing Dashboard", layout="wide")

DEFAULT_DATASET_DIR = r"C:\ml\mfp\archive (1)"
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
SUPABASE_TABLE = "det"


@st.cache_resource
def get_supabase_client() -> Client:
    url = os.getenv("SUPABASE_URL") or st.secrets.get("SUPABASE_URL", "")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
        or st.secrets.get("SUPABASE_SERVICE_ROLE_KEY", "")
        or st.secrets.get("SUPABASE_ANON_KEY", "")
    )
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_ANON_KEY / SUPABASE_SERVICE_ROLE_KEY."
        )
    return create_client(url, key)


@st.cache_resource
def load_mri_artifacts(artifacts_dir: Path = ARTIFACTS_DIR):
    model_path = artifacts_dir / "best_mri_model.keras"
    cm_path = artifacts_dir / "confusion_matrix.npy"
    metrics_path = artifacts_dir / "metrics.json"
    labels_path = artifacts_dir / "class_indices.json"

    if not (model_path.exists() and cm_path.exists() and metrics_path.exists() and labels_path.exists()):
        return None

    model = tf.keras.models.load_model(model_path)
    cm = np.load(cm_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    class_indices = json.loads(labels_path.read_text(encoding="utf-8"))
    idx_to_class = {int(v): k for k, v in class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    return model, cm, metrics, class_names


def preprocess_for_model(rgb_img: np.ndarray, target_size: int = 224) -> np.ndarray:
    resized = cv2.resize(rgb_img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def register_user(email: str, name: str, password: str):
    supabase = get_supabase_client()
    clean_email = email.strip().lower()
    clean_name = name.strip()
    pw_hash = hash_password(password)

    existing = (
        supabase.table(SUPABASE_TABLE)
        .select("email")
        .eq("email", clean_email)
        .limit(1)
        .execute()
    )
    if existing.data:
        return False, "Email already exists."

    try:
        supabase.table(SUPABASE_TABLE).insert(
            {"email": clean_email, "password": pw_hash, "name": clean_name}
        ).execute()
        return True, "Account created. Please log in."
    except Exception as exc:
        msg = str(exc).lower()
        if "duplicate" in msg or "unique" in msg or "23505" in msg:
            return False, "Email already exists."
        return False, f"Registration failed: {exc}"


def login_user(email: str, password: str):
    supabase = get_supabase_client()
    clean_email = email.strip().lower()
    pw_hash = hash_password(password)

    res = (
        supabase.table(SUPABASE_TABLE)
        .select("email, name")
        .eq("email", clean_email)
        .eq("password", pw_hash)
        .limit(1)
        .execute()
    )
    if not res.data:
        return None
    row = res.data[0]
    return (row["email"], row["name"])


@st.cache_data(show_spinner=False)
def index_mri_dataset(root_dir: str) -> pd.DataFrame:
    if not root_dir or not os.path.isdir(root_dir):
        return pd.DataFrame(columns=["split", "label", "filename", "path"])

    rows = []
    for current_root, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.lower().endswith(SUPPORTED_EXTS):
                continue
            full_path = os.path.join(current_root, fname)
            rel_parts = os.path.relpath(full_path, root_dir).split(os.sep)
            split = rel_parts[0] if len(rel_parts) >= 2 else "unknown"
            label = rel_parts[1] if len(rel_parts) >= 3 else "unlabeled"
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "filename": fname,
                    "path": full_path,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["split", "label", "filename", "path"])
    df = pd.DataFrame(rows)
    return df.sort_values(["split", "label", "filename"]).reset_index(drop=True)


def inspect_and_preprocess(path: str, target_size=(224, 224)):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape

    is_pseudo_gray = False
    if c == 3:
        is_pseudo_gray = bool(
            np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
            and np.array_equal(rgb[:, :, 1], rgb[:, :, 2])
        )

    resized = cv2.resize(rgb, target_size)
    normalized = resized.astype(np.float32) / 255.0

    return {
        "path": path,
        "name": os.path.basename(path),
        "raw_shape": rgb.shape,
        "height": h,
        "width": w,
        "channels": c,
        "is_pseudo_gray": is_pseudo_gray,
        "rgb": rgb,
        "resized": resized,
        "normalized": normalized,
    }


def augment_sample(rgb: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
    )
    batch_4d = rgb[np.newaxis, ...].astype(np.float32)
    gen_imgs = [
        np.clip(
            next(datagen.flow(batch_4d, batch_size=1, seed=seed + i))[0], 0, 255
        ).astype(np.uint8)
        for i in range(4)
    ]

    noise = rng.normal(loc=0.0, scale=25.0, size=rgb.shape)
    noisy = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    img_f = rgb.astype(np.float32) / 255.0
    brightness = rng.uniform(-0.2, 0.2)
    contrast = rng.uniform(0.8, 1.2)
    jittered = (np.clip(img_f * contrast + brightness, 0.0, 1.0) * 255).astype(np.uint8)

    return gen_imgs, noisy, jittered


if "auth_user" not in st.session_state:
    st.session_state.auth_user = None

if st.session_state.auth_user is None:
    st.title("MRI Preprocessing Lab — Auth")
    mode = st.sidebar.radio("Menu", ["Login", "Register"])

    if mode == "Register":
        with st.form("reg_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email (e.g. name@example.com)")
            pw = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Create Account")
            if submitted:
                if not (name and email and pw):
                    st.warning("Please fill all fields.")
                else:
                    ok, msg = register_user(email, name, pw)
                    (st.success if ok else st.error)(msg)
    else:
        with st.form("login_form"):
            email = st.text_input("Email")
            pw = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                user = login_user(email, pw)
                if user:
                    st.session_state.auth_user = {"email": user[0], "name": user[1]}
                    st.rerun()
                else:
                    st.error("Invalid email or password.")
    st.stop()

user = st.session_state.auth_user
top_l, top_r = st.columns([6, 1])
with top_l:
    st.title("Brain Tumor MRI Dataset & Preprocessing Dashboard")
    st.caption(f"Signed in as {user['name']} ({user['email']})")
with top_r:
    if st.button("Logout"):
        st.session_state.auth_user = None
        st.rerun()

dataset_dir = st.sidebar.text_input("Dataset Root Path", value=DEFAULT_DATASET_DIR)
img_size = st.sidebar.selectbox("Resize Target", [128, 224, 256], index=1)

df_index = index_mri_dataset(dataset_dir)
if df_index.empty:
    st.warning("No images found. Verify the folder contains Training/Testing class subfolders.")
    st.stop()

splits = sorted(df_index["split"].unique().tolist())
selected_split = st.sidebar.selectbox("Split", splits, index=0)

df_split = df_index[df_index["split"] == selected_split]
labels = sorted(df_split["label"].unique().tolist())
selected_label = st.sidebar.selectbox("Class / Label", ["All"] + labels)

df_filtered = (
    df_split
    if selected_label == "All"
    else df_split[df_split["label"] == selected_label]
)

sample_limit = st.sidebar.slider("Images to Inspect", min_value=5, max_value=30, value=10)

samples = []
meta_rows = []
for _, row in df_filtered.head(sample_limit).iterrows():
    info = inspect_and_preprocess(row["path"], target_size=(img_size, img_size))
    if info:
        info["split"] = row["split"]
        info["label"] = row["label"]
        samples.append(info)
        meta_rows.append(
            {
                "split": row["split"],
                "label": row["label"],
                "filename": info["name"],
                "height": info["height"],
                "width": info["width"],
                "channels": info["channels"],
                "pseudo_gray": info["is_pseudo_gray"],
            }
        )

df_meta = pd.DataFrame(meta_rows)

tab1, tab2, tab3, tab_eval = st.tabs(["Overview & EDA", "Pipeline Stages", "Augmentation Lab", "Model Eval & Predict"])

with tab1:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Dataset Images", len(df_index))
    m2.metric(f"{selected_split} Images", len(df_split))
    m3.metric("Classes Detected", df_split["label"].nunique())
    m4.metric(
        "Pseudo-Gray in Sample",
        int(df_meta["pseudo_gray"].sum()) if not df_meta.empty else 0,
    )

    counts = (
        df_index.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
    )
    st.subheader("Class Distribution Across Splits")
    st.dataframe(counts, use_container_width=True)
    st.bar_chart(counts.T)

    if not df_meta.empty:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.hist(df_meta["width"], bins=10, alpha=0.7, label="Width")
        ax.hist(df_meta["height"], bins=10, alpha=0.7, label="Height")
        ax.set_title(f"Resolution Distribution ({selected_split} Sample)")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    stage = st.radio(
        "Preprocessing Stage",
        ["Original (RGB)", f"Resized ({img_size}x{img_size})", "Normalized (0-1)"],
        horizontal=True,
    )
    cols = st.columns(5)
    for idx, item in enumerate(samples):
        with cols[idx % 5]:
            if stage.startswith("Original"):
                img_show = item["rgb"]
            elif stage.startswith("Resized"):
                img_show = item["resized"]
            else:
                img_show = item["normalized"]
            st.image(
                img_show,
                caption=f"{item['label']} | {item['name']}\n{item['raw_shape']} | gray={item['is_pseudo_gray']}",
                use_container_width=True,
            )

with tab3:
    if not samples:
        st.info("No readable sample images in this filter.")
    else:
        options = [f"{s['label']} / {s['name']}" for s in samples]
        chosen_opt = st.selectbox("Select MRI scan", options)
        chosen = samples[options.index(chosen_opt)]
        seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42)

        gen_imgs, noisy, jittered = augment_sample(chosen["resized"], seed=int(seed))
        aug_cols = st.columns(4)
        for i, g in enumerate(gen_imgs):
            with aug_cols[i]:
                st.image(g, caption=f"Keras Aug {i+1}", use_container_width=True)

        n_col, j_col = st.columns(2)
        n_col.image(noisy, caption="Gaussian Noise", use_container_width=True)
        j_col.image(jittered, caption="Brightness + Contrast Jitter", use_container_width=True)

with tab_eval:
    loaded = load_mri_artifacts()
    if loaded is None:
        st.warning("Artifacts not found in `C:\\ml\\mfp\\artifacts`. Run `train_mri.py` first.")
    else:
        model, cm, metrics, class_names = loaded

        # Evaluation KPIs
        c1, c2, c3 = st.columns(3)
        c1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
        c2.metric("Test Loss", f"{metrics['test_loss']:.4f}")
        c3.metric("Epochs Run", str(metrics.get("epochs_ran", "N/A")))

        # Confusion Matrix Table + Normalized View
        st.subheader("Confusion Matrix (Testing Set)")
        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual: {c}" for c in class_names],
            columns=[f"Pred: {c}" for c in class_names],
        )
        show_norm = st.checkbox("Normalize rows (per-class recall)", value=False)
        if show_norm:
            row_sums = cm_df.sum(axis=1).replace(0, 1)
            st.dataframe(cm_df.div(row_sums, axis=0).round(3), use_container_width=True)
        else:
            st.dataframe(cm_df, use_container_width=True)

        # Single-Scan Prediction
        st.subheader("Single-Scan Prediction")
        uploaded = st.file_uploader("Upload an MRI scan (JPG/PNG)", type=["jpg", "jpeg", "png"])

        rgb_scan = None
        if uploaded is not None:
            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
            bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr is not None:
                rgb_scan = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                st.error("Could not decode the uploaded image.")
        elif samples:
            pick_idx = st.selectbox(
                "Or pick a loaded sample from the sidebar filter",
                options=list(range(len(samples))),
                format_func=lambda i: f"{samples[i]['label']} — {Path(samples[i]['path']).name}",
            )
            rgb_scan = samples[pick_idx]["rgb"]

        if rgb_scan is not None:
            col_img, col_pred = st.columns([1, 1.4])
            with col_img:
                st.image(rgb_scan, caption="Input MRI", use_container_width=True)

            batch = preprocess_for_model(rgb_scan, target_size=224)
            probs = model.predict(batch, verbose=0)[0]
            pred_idx = int(np.argmax(probs))

            with col_pred:
                st.success(f"Predicted: **{class_names[pred_idx]}** ({probs[pred_idx] * 100:.2f}%)")
                prob_df = pd.DataFrame({"Class": class_names, "Probability": probs}).set_index("Class")
                st.bar_chart(prob_df)
                st.caption("Research/screening prototype only — not for clinical diagnosis.")
