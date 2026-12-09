import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Prodigy ML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --bg: #080b16;
  --panel: #11182a;
  --panel-2: #151f35;
  --line: rgba(148,163,184,.16);
  --muted: #9aa9c2;
  --text: #edf3ff;
  --purple: #8b5cf6;
  --cyan: #22d3ee;
}
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(91, 33, 182, .20), transparent 34%),
    radial-gradient(ellipse at 90% 8%, rgba(8, 145, 178, .13), transparent 30%),
    var(--bg);
  color: var(--text);
  font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: rgba(8,11,22,.72); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #10172a 0%, #0b1020 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div { padding-top: 1.4rem; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.035em; }
h1 { font-size: clamp(2rem, 4vw, 3rem) !important; font-weight: 700 !important; }
h2 { font-weight: 600 !important; }
p, label, .stMarkdown { color: var(--text); }
small, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
.hero {
  position: relative; overflow: hidden;
  padding: 2.2rem 2.3rem; border-radius: 24px;
  background: linear-gradient(115deg, rgba(91,33,182,.42), rgba(30,64,175,.28) 48%, rgba(8,145,178,.28));
  border: 1px solid rgba(167,139,250,.28);
  box-shadow: 0 24px 70px rgba(0,0,0,.24);
  margin: .3rem 0 1.5rem;
}
.hero:after {
  content: ''; position: absolute; width: 240px; height: 240px; right: -65px; top: -105px;
  border-radius: 50%; border: 1px solid rgba(255,255,255,.14);
  box-shadow: 0 0 0 28px rgba(255,255,255,.025), 0 0 0 58px rgba(255,255,255,.02);
}
.eyebrow {
  color: #c4b5fd; font-size: .76rem; font-weight: 700; letter-spacing: .16em;
  text-transform: uppercase; margin-bottom: .7rem;
}
.hero h1 { margin: 0 0 .45rem; color: white; }
.hero p { color: #dbeafe; font-size: 1.05rem; max-width: 650px; margin: 0; }
div[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(21,31,53,.96), rgba(15,23,42,.96));
  padding: 1.05rem 1.15rem; border-radius: 18px;
  border: 1px solid var(--line); box-shadow: 0 12px 28px rgba(0,0,0,.14);
}
div[data-testid="stMetricLabel"] { color: #a5b4fc !important; }
div[data-testid="stMetricValue"] { color: #f8fafc !important; font-family: 'Space Grotesk', sans-serif; }
div.stButton > button, div.stDownloadButton > button {
  border: 1px solid rgba(139,92,246,.45); border-radius: 12px;
  background: linear-gradient(105deg, #6d4aff, #2563eb);
  color: white; font-weight: 700; min-height: 2.8rem;
  transition: transform .16s ease, box-shadow .16s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  transform: translateY(-2px); box-shadow: 0 10px 28px rgba(99,102,241,.28);
  border-color: rgba(34,211,238,.6); color: white;
}
div[data-testid="stFileUploader"] section {
  background: rgba(17,24,42,.78); border: 1px dashed rgba(139,92,246,.5);
  border-radius: 16px;
}
div[data-testid="stExpander"], div[data-testid="stDataFrame"], div[data-testid="stAlert"] {
  border-radius: 14px;
}
div[role="radiogroup"] label { padding: .35rem .55rem; border-radius: 9px; }
hr { border-color: var(--line); }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }
#MainMenu, footer { visibility: hidden; }
@media (max-width: 768px) {
  .hero { padding: 1.5rem; border-radius: 18px; }
  .block-container { padding-top: 1rem; }
}
</style>
""", unsafe_allow_html=True)

PAGES = [
    "Overview",
    "Task 1 · House Price",
    "Task 2 · Customer Segmentation",
    "Task 3 · Cats vs Dogs",
    "Task 4 · Hand Gesture",
    "Task 5 · Food Calories",
    "About & Credits",
]
st.sidebar.markdown("""
<div style="padding:.35rem .25rem 1.1rem">
  <div style="font-size:2rem">✦</div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.22rem;font-weight:700;color:#f8fafc">PRODIGY <span style="color:#a78bfa">ML</span></div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.22rem;font-weight:700;color:#f8fafc;margin-top:-.35rem">STUDIO</div>
  <div style="font-size:.72rem;color:#94a3b8;letter-spacing:.12em;text-transform:uppercase;margin-top:.45rem">Intelligence workspace</div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown("<div style='color:#94a3b8;font-size:.72rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;margin:.5rem 0'>Workspace</div>", unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style="padding:.8rem .7rem;background:rgba(139,92,246,.10);border:1px solid rgba(139,92,246,.22);border-radius:13px">
  <div style="font-size:.75rem;color:#c4b5fd;font-weight:700">PROJECT STATUS</div>
  <div style="color:#e2e8f0;font-size:.88rem;margin-top:.35rem">● Five ML modules</div>
  <div style="color:#94a3b8;font-size:.75rem;margin-top:.2rem">Built with Python & Streamlit</div>
</div>
""", unsafe_allow_html=True)


def find_cats_dogs_root():
    candidates = [
        ROOT / "PRODIGY-ML-03" / "dogs_vs_cats_subset" / "dogs_vs_cats_subset",
        ROOT / "PRODIGY-ML-03" / "dogs_vs_cats_subset",
    ]
    for path in candidates:
        if (path / "train").is_dir() and (path / "val").is_dir():
            return path
    return candidates[0]


if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">✦ Your machine learning workspace</div>
      <h1>Build. Explore. Predict.</h1>
      <p>Five practical ML modules, one focused workspace. Explore models, uncover patterns and turn data into predictions.</p>
    </div>
    """, unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Project modules", "5")
    b.metric("Interactive modules", "5")
    c.metric("Build", "MVP")
    modules = [
        ("01", "House Price Prediction", "Multiple Linear Regression", "Dataset-based prediction"),
        ("02", "Customer Segmentation", "K-Means Clustering", "Interactive clustering"),
        ("03", "Cats vs Dogs", "CNN Image Classification", "Upload an image for instant prediction"),
        ("04", "Hand Gesture Recognition", "Trained CNN inference", "Predict from an uploaded image"),
        ("05", "Food Calorie Estimator", "Portion-based estimate", "Manual food selection; not image recognition"),
    ]
    for n, name, algo, status in modules:
        with st.container(border=True):
            x, y = st.columns([3, 2])
            x.markdown(f"**Task {n}: {name}**")
            x.caption(algo)
            y.info(status)
    st.caption("Educational project dashboard. Model outputs are estimates and should not be treated as professional advice.")

elif page == "Task 1 · House Price":
    st.title("🏠 House Price Prediction")
    st.caption("Multiple Linear Regression using the Ames Housing training dataset.")
    data_path = ROOT / "train.csv"
    if not data_path.exists():
        data_path = ROOT / "data" / "train.csv"
    if not data_path.exists():
        st.error("Could not find train.csv. Put the Ames Housing train.csv beside app.py or inside a data folder.")
        st.stop()
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        df = pd.read_csv(data_path)

        df.rename(
            columns={
                "Gr Liv Area": "GrLivArea",
                "Bedroom AbvGr": "BedroomAbvGr",
                "Full Bath": "FullBath"
            },
            inplace=True
        )

        features = ["GrLivArea", "BedroomAbvGr", "FullBath"]
        required = features + ["SalePrice"]
        missing = [col for col in required if col not in df.columns]

        if missing:
            st.error(f"Expected columns missing: {missing}")
            st.stop()

        clean = df[required].apply(pd.to_numeric, errors="coerce").dropna(subset=["SalePrice"])
        X, y = clean[features], clean["SalePrice"]
        required = features + ["SalePrice"]
        missing = [col for col in required if col not in df.columns]
        if missing:
            st.error(f"Expected columns missing: {missing}")
            st.stop()
        clean = df[required].apply(pd.to_numeric, errors="coerce").dropna(subset=["SalePrice"])
        X, y = clean[features], clean["SalePrice"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"${mae:,.0f}")
        m2.metric("RMSE", f"${rmse:,.0f}")
        m3.metric("R² score", f"{r2:.3f}")
        st.subheader("Try a prediction")
        left, right = st.columns(2)
        with left:
            area = st.number_input("Living area (square feet)", 300, 10000, 1500, 50)
            bedrooms = st.number_input("Bedrooms above ground", 0, 10, 3)
            bathrooms = st.number_input("Full bathrooms", 0, 5, 2)
            predict = st.button("Predict house price", type="primary", use_container_width=True)
        with right:
            st.markdown("**Algorithm:** Multiple Linear Regression")
            st.write("**Features:** Living area, bedrooms, full bathrooms")
            st.write(f"**Training rows:** {len(X_train):,}")
            st.write(f"**Testing rows:** {len(X_test):,}")
            st.caption("Metrics use a held-out test split. This simplified model is not a formal property valuation.")
        if predict:
            sample = pd.DataFrame([{"GrLivArea": area, "BedroomAbvGr": bedrooms, "FullBath": bathrooms}])
            st.success(f"Estimated sale price: ${float(model.predict(sample)[0]):,.0f}")
        with st.expander("Dataset preview"):
            st.dataframe(df[required].head(10), use_container_width=True)
    except Exception as exc:
        st.exception(exc)

elif page == "Task 2 · Customer Segmentation":
    st.title("🧑‍🤝‍🧑 Customer Segmentation")
    st.caption("K-Means clustering using age, annual income and spending score.")
    data_path = ROOT / "PRODIGY-ML-02" / "clustered dataset.csv"
    if not data_path.exists():
        st.error("Could not find PRODIGY-ML-02/clustered dataset.csv.")
        st.stop()
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv(data_path)
        cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
        if not all(col in df.columns for col in cols):
            st.error(f"Expected columns not found. Available columns: {list(df.columns)}")
            st.stop()
        data = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(data) < 3:
            st.error("Not enough valid rows for clustering.")
            st.stop()
        st.write(f"Dataset contains **{len(data)}** valid customer records.")
        k = st.slider("Number of customer segments (K)", 2, 8, 5)
        scaled = StandardScaler().fit_transform(data)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        result = data.copy()
        result["Predicted Cluster"] = labels.astype(str)
        a, b = st.columns(2)
        a.metric("Customer segments", k)
        b.metric("Inertia", f"{km.inertia_:.2f}")
        st.subheader("Cluster visualization")
        st.scatter_chart(result, x="Annual Income (k$)", y="Spending Score (1-100)", color="Predicted Cluster")
        st.subheader("Segment profiles")
        st.dataframe(result.groupby("Predicted Cluster")[cols].mean().round(1), use_container_width=True)
        st.subheader("Clustered records")
        st.dataframe(result, use_container_width=True)
        st.download_button("Download clustered results (CSV)", result.to_csv(index=False).encode("utf-8"),
                           "customer_segments.csv", "text/csv")
        st.caption("Cluster IDs are arbitrary labels, not customer rankings.")
    except Exception as exc:
        st.exception(exc)

elif page == "Task 3 · Cats vs Dogs":
    st.title("🐶 Cats vs Dogs Image Classification")
    st.caption("Use the saved CNN model for predictions. Training is available when the labelled dataset folders are present.")

    data_root = find_cats_dogs_root()
    train_dir, val_dir = data_root / "train", data_root / "val"
    dataset_available = train_dir.is_dir() and val_dir.is_dir()
    model_path = MODELS / "cats_dogs_cnn.keras"

    @st.cache_resource
    def load_cats_model(path_string, modified):
        import tensorflow as tf
        p = Path(path_string)
        if p.exists():
            return tf.keras.models.load_model(p)
        return None

    if model_path.exists():
        try:
            cats_model = load_cats_model(str(model_path), model_path.stat().st_mtime)
            st.success("A saved Cats vs Dogs model was found and is ready for predictions.")
        except Exception as exc:
            cats_model = None
            st.warning(f"Saved model could not be loaded: {exc}")
    else:
        cats_model = None
        st.warning("No trained Cats vs Dogs model found. Upload the labelled train and val folders to enable training.")

    if dataset_available:
        st.info("The test folder has numeric filenames without verified labels. This page evaluates on the labelled validation folder only.")
        st.write(f"**Train folder:** `{train_dir}`")
        st.write(f"**Validation folder:** `{val_dir}`")
    else:
        st.info("Training dataset folders are not included in this cloud deployment. You can still use the saved model below to classify uploaded images.")

    if dataset_available and st.button("Train / retrain Cats vs Dogs model", type="primary"):
        try:
            import tensorflow as tf

            def collect(folder):
                paths, labels = [], []
                for file in folder.iterdir():
                    if not file.is_file() or file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                        continue
                    name = file.name.lower()
                    if name.startswith("cat."):
                        paths.append(str(file)); labels.append(0)
                    elif name.startswith("dog."):
                        paths.append(str(file)); labels.append(1)
                return paths, labels

            train_paths, train_labels = collect(train_dir)
            val_paths, val_labels = collect(val_dir)
            if len(train_paths) < 10 or len(val_paths) < 4:
                st.error("Could not find enough labelled cat.* and dog.* images.")
            else:
                st.write(f"Training images: {len(train_paths)} | Validation images: {len(val_paths)}")

                def make_dataset(paths, labels, training=False):
                    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
                    if training:
                        ds = ds.shuffle(len(paths), seed=42)

                    def load_image(path, label):
                        raw = tf.io.read_file(path)
                        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
                        image.set_shape([None, None, 3])
                        image = tf.image.resize(image, [150, 150])
                        image = tf.cast(image, tf.float32) / 255.0
                        return image, tf.cast(label, tf.float32)

                    return ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)

                train_ds = make_dataset(train_paths, train_labels, True)
                val_ds = make_dataset(val_paths, val_labels)
                model = tf.keras.Sequential([
                    tf.keras.layers.Input(shape=(150, 150, 3)),
                    tf.keras.layers.Conv2D(32, 3, activation="relu"),
                    tf.keras.layers.MaxPooling2D(),
                    tf.keras.layers.Conv2D(64, 3, activation="relu"),
                    tf.keras.layers.MaxPooling2D(),
                    tf.keras.layers.Conv2D(128, 3, activation="relu"),
                    tf.keras.layers.MaxPooling2D(),
                    tf.keras.layers.Flatten(),
                    tf.keras.layers.Dense(128, activation="relu"),
                    tf.keras.layers.Dropout(0.4),
                    tf.keras.layers.Dense(1, activation="sigmoid"),
                ])
                model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
                progress = st.progress(0)
                status = st.empty()

                class Progress(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, epoch, logs=None):
                        logs = logs or {}
                        progress.progress((epoch + 1) / 8)
                        status.write(
                            f"Epoch {epoch + 1}/8 — loss: {logs.get('loss', 0):.4f}, "
                            f"validation accuracy: {logs.get('val_accuracy', 0):.3f}"
                        )

                model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[Progress()], verbose=0)
                model.save(model_path)
                st.cache_resource.clear()
                val_loss, val_acc = model.evaluate(val_ds, verbose=0)
                st.success(f"Training complete. Validation accuracy: {val_acc:.2%}")
                st.caption("Validation accuracy is not a substitute for evaluation on an independently labelled test set.")
                cats_model = model
        except Exception as exc:
            st.exception(exc)

    if cats_model is not None:
        st.subheader("Classify an image")
        upload = st.file_uploader("Upload a cat or dog image", type=["jpg", "jpeg", "png"], key="catdog_upload")
        if upload:
            try:
                image = Image.open(upload).convert("RGB")
                st.image(image, caption="Uploaded image", width=300)
                arr = np.asarray(image.resize((150, 150)), dtype=np.float32) / 255.0
                score = float(cats_model.predict(np.expand_dims(arr, 0), verbose=0).reshape(-1)[0])
                label = "Dog" if score >= 0.5 else "Cat"
                confidence = score if score >= 0.5 else 1 - score
                st.success(f"Prediction: **{label}** — confidence {confidence:.1%}")
            except Exception as exc:
                st.error(f"Could not process this image: {exc}")

elif page == "Task 4 · Hand Gesture":
    st.title("✋ Hand Gesture Recognition")
    st.caption("Prediction using your saved 10-class gesture CNN model.")
    model_path = MODELS / "hand_gesture_model.keras"
    class_path = MODELS / "gesture_classes.json"
    if not model_path.exists() or not class_path.exists():
        st.error("Required files missing. Expected models/hand_gesture_model.keras and models/gesture_classes.json.")
        st.stop()
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        with open(class_path, "r", encoding="utf-8") as f:
            classes = json.load(f)
        st.write(f"**Model input:** {model.input_shape} | **Classes:** {len(classes)}")
        upload = st.file_uploader("Upload a hand gesture image", type=["jpg", "jpeg", "png"], key="gesture_upload")
        if upload:
            image = Image.open(upload).convert("RGB")
            st.image(image, caption="Uploaded gesture", width=320)
            size = model.input_shape[1:3]
            arr = np.asarray(image.resize((size[1], size[0])), dtype=np.float32)
            scores = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
            order = np.argsort(scores)[::-1][:3]
            def pretty(value):
                return str(value).split("_", 1)[-1].replace("_", " ").title()
            best = int(order[0])
            st.success(f"Predicted gesture: **{pretty(classes[best])}** ({float(scores[best]):.1%})")
            st.subheader("Top 3 predictions")
            for idx in order:
                st.write(f"{pretty(classes[int(idx)])}: {float(scores[int(idx)]):.1%}")
                st.progress(float(scores[int(idx)]))
            st.caption("Prediction confidence is the model's output score, not a guarantee of correctness.")
    except Exception as exc:
        st.exception(exc)

elif page == "Task 5 · Food Calories":
    st.title("🍎 Food Calorie Estimator")
    st.caption("Estimate calories from a selected food and portion weight.")
    st.warning("This MVP does not identify food from an image. Choose the food manually; calorie values are approximate reference estimates.")
    calories_per_100g = {
        "Apple": 52, "Banana": 89, "Orange": 47, "Rice (cooked)": 130,
        "Roti / Chapati": 297, "Paneer": 265, "Dal (cooked)": 116,
        "Boiled potato": 87, "Idli": 58, "Dosa": 168, "Poha": 130,
        "Oats (cooked)": 71, "Chicken breast (cooked)": 165,
        "Mixed salad": 25, "Watermelon": 30, "Almonds": 579,
    }
    food = st.selectbox("Select food item", list(calories_per_100g))
    grams = st.number_input("Portion weight (grams)", min_value=1, max_value=2000, value=100, step=10)
    kcal = calories_per_100g[food] * grams / 100
    a, b = st.columns(2)
    a.metric("Estimated calories", f"{kcal:.0f} kcal")
    b.metric("Calories per 100 g", f"{calories_per_100g[food]} kcal")
    st.info(f"Estimated energy for {grams} g of {food}: **{kcal:.0f} kcal**.")
    st.caption("Actual calories vary by recipe, ingredients, cooking method, brand and serving size. Values are approximate.")

elif page == "About & Credits":
    st.title("About Prodigy ML Studio")
    st.markdown("""
    **Prodigy ML Studio** combines five internship-task demonstrations in one Streamlit application.

    - **Task 1:** Ames Housing data, Multiple Linear Regression using living area, bedrooms and bathrooms.
    - **Task 2:** Customer segmentation using K-Means on age, annual income and spending score.
    - **Task 3:** CNN trained from locally available labelled cat/dog train and validation images.
    - **Task 4:** Inference using the saved hand gesture model and class mapping file.
    - **Task 5:** Manual food and portion calorie estimator; it is not an automatic image classifier.

    **Attribution:** Retain the original authors' attribution for any reused notebooks, datasets or code. Mention which parts were adapted and which were newly implemented.
    """)
    st.warning("This is an educational MVP. Verify each module on your own machine before presenting or claiming final performance.")
