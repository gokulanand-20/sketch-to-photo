import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import io
import requests
from serpapi import GoogleSearch
import numpy as np
import cv2
from skimage.feature import hog
from skimage import exposure
from scipy.spatial.distance import cosine
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from datetime import datetime

# ====================== CONFIG ======================
st.set_page_config(page_title="Smart Sketch Matcher", layout="wide")

SERPAPI_KEY = "your-api-key-here"

SKETCH_DIR = "sketches"
os.makedirs(SKETCH_DIR, exist_ok=True)

# Pre-defined search queries
CLASS_QUERIES = {
    "car": "modern car side view realistic photo",
    "house": "house home exterior architecture",
    "person": "person standing full body front view",
    "flower": "beautiful flower close up nature",
    "star": "gold star shape decoration",
    "ball": "colorful ball sphere round",
}

# === OUR SAFE SESSION STATE KEYS (DO NOT TOUCH canvas, uploaded_file, etc.) ===
SAFE_KEYS = [
    'image', 'current_results', 'object_type', 'analysis_data',
    'sketch_hog', 'multi_scale_hog', 'hog_visualization',
    'save_label'  # from selectbox
]

# Initialize only our keys
for key in SAFE_KEYS:
    if key not in st.session_state:
        st.session_state[key] = None

# ====================== HOG FEATURES ======================
def extract_hog_features(image, scale=(128, 128)):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    enhanced = cv2.addWeighted(binary, 0.7, cv2.Canny(gray, 50, 150), 0.3, 0)
    resized = cv2.resize(enhanced, scale)
    features, viz = hog(resized, orientations=12, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm='L2-Hys', visualize=True, feature_vector=True)
    viz = exposure.rescale_intensity(viz, in_range=(0, 10))
    return features, viz

def hog_similarity(feat1, feat2):
    return max(0, 1 - cosine(feat1, feat2)) * 100

# ====================== SAVE & LOAD SKETCHES ======================
def save_sketch(image, label):
    class_dir = os.path.join(SKETCH_DIR, label)
    os.makedirs(class_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(class_dir, f"{timestamp}.png")
    image.save(path)
    return path

def load_reference_sketches():
    refs = {}
    for cls in CLASS_QUERIES.keys():
        path = os.path.join(SKETCH_DIR, cls)
        if os.path.exists(path):
            sketches = []
            for f in os.listdir(path):
                if f.endswith(".png"):
                    try:
                        img = Image.open(os.path.join(path, f)).convert("RGB")
                        feats, _ = extract_hog_features(np.array(img))
                        sketches.append(feats)
                    except:
                        continue
            if sketches:
                refs[cls] = np.mean(sketches, axis=0)
    return refs

# ====================== CLASSIFY USING SAVED SKETCHES ======================
def classify_with_references(current_hog):
    refs = load_reference_sketches()
    if not refs:
        return "object", 0
    similarities = {}
    for cls, ref_hog in refs.items():
        sim = hog_similarity(current_hog, ref_hog)
        similarities[cls] = sim
    if not similarities:
        return "object", 0
    best = max(similarities.items(), key=lambda x: x[1])
    return best[0], best[1]

# ====================== SEARCH & MATCH ======================
def search_photos(query):
    try:
        params = {
            "engine": "google_images", "q": query, "api_key": SERPAPI_KEY,
            "num": 40, "ijn": 0
        }
        search = GoogleSearch(params)
        results = search.get_dict().get('images_results', [])[:30]
        images = []
        for r in results:
            url = r.get('thumbnail') or r.get('original')
            if url and url.startswith('http'):
                images.append({'url': url, 'title': r.get('title', '')})
        return images
    except Exception as e:
        st.error(f"Search error: {e}")
        return []

def match_photo_to_sketch(photo_url, sketch_hog):
    try:
        response = requests.get(photo_url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        if response.status_code == 200:
            img = Image.open(io.BytesIO(response.content)).convert('RGB')
            photo_hog, _ = extract_hog_features(np.array(img))
            sim = hog_similarity(sketch_hog, photo_hog)
            return {'image': img, 'similarity': sim, 'success': True}
    except:
        pass
    return {'success': False}

def parallel_match(photos, sketch_hog):
    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(match_photo_to_sketch, p['url'], sketch_hog) for p in photos]
        for future in as_completed(futures):
            r = future.result()
            if r.get('success'):
                results.append(r)
    return sorted(results, key=lambda x: x['similarity'], reverse=True)[:10]

# ====================== UI ======================
st.title("Smart Sketch-to-Photo Matcher")
st.markdown("**Draw → Save Sketches → Classify → Match Real Photos**")

with st.expander("How It Works"):
    st.markdown("""
    1. **Draw** and **Save** sketches for `car`, `house`, etc.
    2. App computes **average HOG** of saved sketches per class
    3. New sketch → **HOG compare** → best match = detected class
    4. Search **real photos** using **pre-defined query**
    5. **HOG match** → top 10 accurate photos
    """)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Draw Sketch")
    canvas = st_canvas(
        stroke_width=4, stroke_color="black", background_color="white",
        height=500, width=500, drawing_mode="freedraw", key="canvas"
    )

    if canvas.image_data is not None:
        img = Image.fromarray(canvas.image_data.astype('uint8')).convert("RGBA")
        white = Image.new("RGB", img.size, "white")
        white.paste(img, mask=img.split()[3])
        st.session_state.image = white

    # === BUTTONS ===
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        if st.button("Clear", use_container_width=True):
            # ONLY CLEAR OUR SAFE KEYS
            for key in SAFE_KEYS:
                if key in st.session_state:
                    st.session_state[key] = None
            st.rerun()

    with col_b:
        # Use a unique key to avoid conflict
        label = st.selectbox("Save as", [""] + list(CLASS_QUERIES.keys()), key="save_selectbox")
        if st.button("Save Sketch", disabled=not label, use_container_width=True):
            path = save_sketch(st.session_state.image, label)
            st.success(f"Saved: `{path}`")
            st.rerun()

    with col_c:
        if st.button("Find Matches", type="primary", use_container_width=True):
            if not st.session_state.image:
                st.warning("Draw something first!")
            else:
                with st.spinner("Extracting HOG features..."):
                    sketch_hog, hog_viz = extract_hog_features(np.array(st.session_state.image))
                    st.session_state.sketch_hog = sketch_hog
                    st.session_state.hog_visualization = hog_viz

                with st.spinner("Classifying using saved sketches..."):
                    obj_type, confidence = classify_with_references(sketch_hog)
                    st.session_state.object_type = obj_type
                    st.session_state.analysis_data = {"confidence": confidence}

                if obj_type != "object" and confidence > 30:
                    query = CLASS_QUERIES.get(obj_type, f"{obj_type} photo")
                    with st.spinner(f"Searching: {query}"):
                        photos = search_photos(query)
                    if photos:
                        with st.spinner("HOG matching real photos..."):
                            matches = parallel_match(photos, sketch_hog)
                            st.session_state.current_results = matches
                else:
                    st.warning("Not enough saved sketches. Save at least 1 per class.")
                st.rerun()

    # Show HOG viz
    if st.session_state.hog_visualization is not None:
        st.image(st.session_state.hog_visualization, caption="HOG Edge Detection", width=500)

with col2:
    st.subheader("Top Matching Photos")

    # Show classification result
    if st.session_state.analysis_data:
        conf = st.session_state.analysis_data['confidence']
        color = "green" if conf > 70 else "orange" if conf > 50 else "red"
        st.metric("Detected Class", st.session_state.object_type.upper(),
                  delta=f"{conf:.1f}% confidence")

    # Show matches
    if st.session_state.current_results:
        st.success(f"Found {len(st.session_state.current_results)} top matches")
        for i, r in enumerate(st.session_state.current_results, 1):
            with st.container():
                st.markdown(f"### Match #{i}")
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.image(r['image'], use_container_width=True)
                with c2:
                    sim = r['similarity']
                    label = "Excellent" if sim >= 70 else "Good" if sim >= 50 else "Fair"
                    st.metric("Similarity", f"{sim:.1f}%", delta=label)
                st.divider()
    else:
        st.info("**Steps:**\n1. Draw\n2. Save as `car`, `house`, etc.\n3. Draw new sketch\n4. Click **Find Matches**")

    # Show saved sketch count
    with st.expander("Saved Sketches Count"):
        total = 0
        for cls in CLASS_QUERIES.keys():
            path = os.path.join(SKETCH_DIR, cls)
            count = len([f for f in os.listdir(path) if f.endswith(".png")]) if os.path.exists(path) else 0
            st.write(f"**{cls.upper()}**: {count}")
            total += count
        st.write(f"**Total**: {total}")

st.caption("No ML • Save Your Sketches • Smart Classification • Accurate Matching")