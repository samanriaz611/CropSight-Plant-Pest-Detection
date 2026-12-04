"""Streamlit interface for the trained crop pest detection model."""

import csv
import base64
import hashlib
import html
import os
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("STREAMLIT_CONFIG_DIR", str(ROOT / ".streamlit"))

import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


MODEL_CANDIDATES = (
    ROOT / "best.pt",
)
RUN_MODEL_CANDIDATES = sorted(
    (ROOT / "runs" / "detect").glob("*/weights/best.pt"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)

PEST_GUIDANCE = {
    "ants": {
        "do": "Check nearby leaves and stems for aphids or other sap-feeding insects; ants may be tending them.",
        "monitor": "Look for honeydew, curled leaves, and ant trails on several plants.",
        "avoid": "Do not treat ants alone before checking for the underlying insect source.",
    },
    "bees": {
        "do": "Leave bees undisturbed and note where they are visiting.",
        "monitor": "Check whether activity is pollination or a nest near a work area.",
        "avoid": "Avoid spraying or disturbing bees. Contact a beekeeper if a nest presents a safety concern.",
    },
    "beetles": {
        "do": "Inspect leaves, stems, and fruit for fresh feeding damage; identify the beetle before action.",
        "monitor": "Check several plants and record whether damage is increasing.",
        "avoid": "Avoid broad treatment based on an image label alone; many beetles are not crop pests.",
    },
    "caterpillars": {
        "do": "Inspect leaf undersides for larvae and egg clusters; remove small numbers by hand if practical.",
        "monitor": "Look for fresh chewing damage and check nearby plants.",
        "avoid": "Avoid harming beneficial insects; confirm the species and local guidance before any treatment.",
    },
    "earthworms": {
        "do": "Usually no pest action is needed; earthworms generally support healthy soil.",
        "monitor": "Check that the crop itself shows damage before considering any intervention.",
        "avoid": "Avoid pesticides or other controls aimed at earthworms without expert advice.",
    },
    "earwigs": {
        "do": "Inspect seedlings and leaves for actual feeding damage before taking action.",
        "monitor": "Check plants and nearby damp hiding places after dark.",
        "avoid": "Avoid control measures unless crop damage is confirmed; earwigs can also be beneficial.",
    },
    "grasshoppers": {
        "do": "Scout crop edges and young plants for fresh chewing damage.",
        "monitor": "Compare affected and unaffected plants and note whether damage is spreading.",
        "avoid": "Avoid choosing a treatment from the image alone; ask local agricultural extension about regional options.",
    },
    "moths": {
        "do": "Look for eggs or caterpillars; the adult moth may not be the damaging life stage.",
        "monitor": "Check leaf undersides and nearby lights or traps where appropriate.",
        "avoid": "Avoid treating adult moths without identifying the species and crop risk.",
    },
    "slugs": {
        "do": "Inspect at night or after watering and hand-remove small numbers when practical.",
        "monitor": "Look for fresh irregular holes and slime trails around vulnerable plants.",
        "avoid": "Avoid excess irrigation and unverified chemical remedies.",
    },
    "snails": {
        "do": "Hand-pick visible snails when practical and protect seedlings with suitable physical barriers.",
        "monitor": "Check for fresh feeding damage, especially after damp weather.",
        "avoid": "Avoid unverified remedies; keep any control products away from children, pets, and wildlife.",
    },
    "wasps": {
        "do": "Keep distance and observe whether wasps are visiting flowers or a nest.",
        "monitor": "Note nest location only from a safe distance.",
        "avoid": "Never disturb a nest. Contact a qualified local professional if it is near people or livestock.",
    },
    "weevils": {
        "do": "Inspect leaves, roots, and stored produce for feeding signs; species differ in what they attack.",
        "monitor": "Record affected plant parts and check neighboring plants or stored produce.",
        "avoid": "Avoid treatment until the weevil and crop damage are confirmed with local guidance.",
    },
}

DEFAULT_GUIDANCE = {
    "do": "Confirm the insect and inspect the crop for actual damage before acting.",
    "monitor": "Check several nearby plants and record whether symptoms or insect numbers are increasing.",
    "avoid": "Do not apply a treatment based only on an automated image prediction.",
}


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    """Load the trained model once and reuse it across Streamlit interactions."""
    return YOLO(model_path)


def pest_advice(class_name: str) -> dict[str, str]:
    """Return cautious, practical scouting steps for a detected dataset class."""
    return PEST_GUIDANCE.get(class_name.strip().lower(), DEFAULT_GUIDANCE)


def calculate_weather_risk(temperature_c: float, humidity_pct: float, rain_pct: float) -> tuple[str, int]:
    """Estimate a simple scouting-risk label from manually entered weather values."""
    score = 0
    if humidity_pct >= 80:
        score += 35
    elif humidity_pct >= 65:
        score += 20
    if rain_pct >= 70:
        score += 35
    elif rain_pct >= 40:
        score += 20
    if 20 <= temperature_c <= 30:
        score += 20
    if humidity_pct >= 65 and temperature_c >= 18:
        score += 10

    score = min(score, 100)
    if score >= 70:
        return "High", score
    if score >= 40:
        return "Moderate", score
    return "Low", score


def calculate_severity(detections: list[tuple[str, float, list[float]]]) -> tuple[str, int]:
    """Create a non-diagnostic visual severity score for dashboard prioritization."""
    if not detections:
        return "None", 0

    average_confidence = sum(score for _, score, _ in detections) / len(detections)
    distinct_classes = len({class_name for class_name, _, _ in detections})
    score = round(min(len(detections) * 12 + distinct_classes * 10 + average_confidence * 28, 100))
    if score >= 70:
        label = "High"
    elif score >= 40:
        label = "Moderate"
    else:
        label = "Low"
    return label, score


def _image_to_bytes(image: Image.Image, image_format: str) -> bytes:
    """Encode a PIL image for Streamlit's download button."""
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def build_report_html(
    image: Image.Image,
    image_name: str,
    detections: list[tuple[str, float, list[float]]],
    crop_name: str,
    field_name: str,
    notes: str,
    confidence_threshold: float,
) -> str:
    """Build a portable, self-contained field report with safe HTML escaping."""
    grouped: dict[str, list[float]] = {}
    for class_name, score, _ in detections:
        grouped.setdefault(class_name, []).append(score)

    rows = []
    for class_name, scores in sorted(grouped.items()):
        advice = pest_advice(class_name)
        rows.append(
            "<tr>"
            f"<td>{html.escape(class_name)}</td>"
            f"<td>{len(scores)}</td>"
            f"<td>{sum(scores) / len(scores):.0%}</td>"
            f"<td>{html.escape(advice['do'])}</td>"
            f"<td>{html.escape(advice['monitor'])}</td>"
            f"<td>{html.escape(advice['avoid'])}</td>"
            "</tr>"
        )
    results_table = (
        "<table><thead><tr><th>Detected class</th><th>Count</th><th>Avg. confidence</th>"
        "<th>First steps</th><th>Monitor</th><th>Avoid</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        if rows
        else "<p>No insect classes were detected above the selected confidence threshold.</p>"
    )
    annotated_image = base64.b64encode(_image_to_bytes(image, "JPEG")).decode("ascii")
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CropSight Field Inspection</title>
<style>
body{{margin:0;background:#0a100d;color:#edf5ef;font:15px/1.6 Segoe UI,Arial,sans-serif}}
main{{max-width:1100px;margin:36px auto;padding:32px;background:#111a15;border:1px solid #293a32;border-radius:20px}}
h1,h2{{color:#6ed39b}}h1{{margin-bottom:4px}}.muted{{color:#aab8ae}}
.pill{{display:inline-block;margin:8px 8px 8px 0;padding:5px 12px;border:1px solid #365142;border-radius:30px;color:#b9efce}}
img{{display:block;max-width:100%;max-height:680px;margin:18px auto;border-radius:12px}}
.table-wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;min-width:760px}}
th,td{{padding:11px;text-align:left;vertical-align:top;border-bottom:1px solid #293a32}}
th{{color:#9edab4;background:#17241b}}.notice{{padding:14px;border:1px solid #715e2e;border-radius:12px;background:#241e11;color:#f0d99b}}
@media print{{body{{background:white;color:#111}}main{{max-width:none;margin:0;background:white;color:#111;border:0}}h1,h2{{color:#174b35}}.notice{{color:#333}}}}
</style></head><body><main>
<p class="muted">CROPSIGHT · FIELD INSPECTION</p><h1>Insect scouting report</h1>
<p class="muted">Generated {html.escape(generated_at)} · Image: {html.escape(image_name)}</p>
<span class="pill">Crop: {html.escape(crop_name)}</span>
<span class="pill">Field: {html.escape(field_name or "Not specified")}</span>
<span class="pill">Confidence threshold: {confidence_threshold:.0%}</span>
<p class="muted">Image size: {image.width} × {image.height} px · Detected objects: {len(detections)}</p>
<div class="notice"><strong>Important:</strong> This model was trained as a quick experiment and has limited validation performance.
Treat labels as suggestions, confirm insects and crop damage in the field, and follow local agricultural guidance.
This report does not diagnose crop disease or prescribe pesticide use.</div>
<h2>Annotated image</h2><img src="data:image/jpeg;base64,{annotated_image}" alt="Image annotated with model detections">
<h2>Findings and scouting actions</h2><div class="table-wrap">{results_table}</div>
<h2>Field notes</h2><p>{html.escape(notes) if notes.strip() else "No notes recorded."}</p>
</main></body></html>"""


st.set_page_config(page_title="CropSight | Pest Intelligence", page_icon="🌿", layout="wide")
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --ink: #edf5ef;
        --muted: #9aaba0;
        --green: #6ed39b;
        --green-dark: #173f30;
        --line: #293a32;
        --surface: #121d18;
        --canvas: #0a100d;
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--canvas);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(10, 16, 13, .92); }
    [data-testid="stMain"] *, [data-testid="stSidebar"] * {
        color: inherit;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p,
    [data-testid="stFileUploader"] small {
        color: var(--muted);
    }
    [data-testid="stMain"] .block-container {
        max-width: 1280px;
        padding: 2rem 2.5rem 4rem;
    }
    [data-testid="stSidebar"] {
        background: #0e1712;
        border-right: 1px solid var(--line);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 0 0 1.6rem;
        color: var(--ink);
        font-size: 1.08rem;
        font-weight: 750;
        letter-spacing: -0.02em;
    }
    .brand-mark {
        display: grid;
        width: 40px;
        height: 40px;
        place-items: center;
        border-radius: 13px;
        background: #19382a;
        font-size: 1.25rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        margin: 0 0 1.5rem;
        padding: 2.2rem 2.4rem;
        border: 1px solid #294335;
        border-radius: 22px;
        background: radial-gradient(ellipse at 92% 10%, #1b3a2a 0%, transparent 42%),
                    linear-gradient(115deg, #111b15 5%, #101a14 100%);
    }
    .hero:after {
        position: absolute;
        top: -90px;
        right: -40px;
        width: 270px;
        height: 270px;
        border: 1px solid rgba(35, 118, 83, .11);
        border-radius: 50%;
        box-shadow: 0 0 0 34px rgba(35, 118, 83, .035),
                    0 0 0 70px rgba(35, 118, 83, .025);
        content: "";
    }
    .eyebrow {
        margin-bottom: .7rem;
        color: var(--green);
        font-size: .73rem;
        font-weight: 750;
        letter-spacing: .13em;
        text-transform: uppercase;
        color: var(--green);
    }
    .hero h1 {
        margin: 0 0 .55rem;
        color: var(--ink);
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 760;
        letter-spacing: -.055em;
        line-height: 1.12;
    }
    .hero p {
        max-width: 620px;
        margin: 0;
        color: #a7b7ab;
        font-size: 1rem;
        line-height: 1.7;
    }
    .section-heading {
        margin: 1.5rem 0 .2rem;
        color: var(--ink);
        font-size: 1.12rem;
        font-weight: 700;
        letter-spacing: -.02em;
    }
    .section-note {
        margin-bottom: 1rem;
        color: var(--muted);
        font-size: .88rem;
    }
    [data-testid="stMetric"] {
        padding: 1rem 1.15rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--surface);
        box-shadow: 0 8px 26px rgba(0, 0, 0, .13);
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
        font-size: .82rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-weight: 720;
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #496451;
        border-radius: 16px;
        background: #111a15;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--green);
        background: #142119;
    }
    [data-testid="stImage"] img {
        border: 1px solid var(--line);
        border-radius: 16px;
    }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 13px;
        background: var(--surface);
    }
    .setup-card {
        margin: .5rem 0 1.5rem;
        padding: 1.15rem 1.3rem;
        border: 1px solid #67552b;
        border-radius: 15px;
        background: #211b10;
        color: #e6d39e;
        line-height: 1.65;
    }
    .setup-card strong { color: #f4dda0; }
    .footer-note {
        margin-top: 1.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: .8rem;
        line-height: 1.6;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
    }
    [data-testid="stTextInput"] input, [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stNumberInput"] input, [data-testid="stTextArea"] textarea {
        border-color: #34483b;
        background: #111a15;
        color: var(--ink);
    }
    [data-baseweb="tab-list"] { gap: .35rem; border-bottom-color: var(--line); }
    [data-baseweb="tab"] { color: var(--muted); }
    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--green);
        border-bottom-color: var(--green);
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stProgressBar"] > div > div { background: var(--green); }
    </style>
    """,
    unsafe_allow_html=True,
)

model_path = next(
    (path for path in (*MODEL_CANDIDATES, *RUN_MODEL_CANDIDATES) if path.is_file()),
    None,
)
model_ready = model_path is not None

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">🌿</span>'
        '<span>CropSight <span style="color:#819087;font-weight:500">/ Intelligence</span></span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Analysis settings")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.10,
        step=0.05,
        help="Lower values can find more small or faint insects but may add false detections.",
        disabled=not model_ready,
    )
    image_size = st.selectbox(
        "Detection detail",
        options=[640, 960, 1280],
        index=0,
        help="Larger sizes can help with small insects but take longer.",
        disabled=not model_ready,
    )
    st.caption("Lower confidence can find faint insects but may increase false positives; verify each result.")
    st.divider()
    st.markdown("#### Model status")
    if model_ready:
        st.success("Experimental model ready")
        st.caption(model_path.name)
        st.caption("Quick CPU training · verify detections in the field.")
    else:
        st.warning("Training required")
        st.caption("Train your dataset to enable image analysis.")
    st.divider()
    st.markdown("#### Weather-risk inputs")
    temperature_c = st.number_input("Temperature (°C)", min_value=-20.0, max_value=55.0, value=25.0, step=1.0)
    humidity_pct = st.slider("Humidity (%)", min_value=0, max_value=100, value=70, step=1)
    rain_pct = st.slider("Recent rain likelihood (%)", min_value=0, max_value=100, value=40, step=5)
    st.divider()
    st.markdown("#### Field details")
    crop_option = st.selectbox(
        "Crop",
        ["Not specified", "Tomato", "Potato", "Cotton", "Maize", "Wheat", "Rice", "Other"],
    )
    crop_name = (
        st.text_input("Crop name", placeholder="Enter crop")
        if crop_option == "Other"
        else crop_option
    )
    field_name = st.text_input(
        "Field / plot ID",
        placeholder="e.g. North field, Plot 2",
    )
    field_notes = st.text_area(
        "Field notes",
        placeholder="Add visible crop symptoms or scouting observations",
        height=90,
    )
    st.markdown(
        '<div class="footer-note">CropSight assists visual scouting. '
        'Always verify findings before taking action.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Crop health · Visual intelligence</div>
      <h1>Know what’s in your crop.</h1>
      <p>Upload a field image to identify insect classes, review confidence, and get practical
      scouting guidance — all in one place.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

overview = st.columns(3)
overview[0].metric("Detection model", "Ready" if model_ready else "Setup needed")
overview[1].metric("Trained classes", f"{len(PEST_GUIDANCE)} insect classes")
overview[2].metric("Analysis mode", "Single or batch")

st.markdown('<div class="section-heading">Field feature dashboard</div>', unsafe_allow_html=True)
weather_label, weather_score = calculate_weather_risk(temperature_c, humidity_pct, rain_pct)
dashboard_cards = st.columns(5)
dashboard_cards[0].metric("Pest alerts", "Stand by", delta="After image analysis", border=True)
dashboard_cards[1].metric("Weather risk", weather_label, f"{weather_score}/100", border=True)
dashboard_cards[2].metric("Severity score", "Pending", border=True)
dashboard_cards[3].metric("Action checklist", "0 / 5", border=True)
dashboard_cards[4].metric("Inspection history", str(len(st.session_state.get("inspection_log", []))), "saved inspections", border=True)

st.markdown('<div class="section-heading">Start an inspection</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-note">Use a clear, well-lit crop photo for the best results. '
    'Upload one or several JPG, PNG or WEBP photos to inspect them together.</div>',
    unsafe_allow_html=True,
)

if not model_ready:
    st.markdown(
        """
        <div class="setup-card">
          <strong>Your workspace is ready; the trained detector is not available yet.</strong><br>
          Run the two commands below from the project folder. Once training creates
          <code>runs/detect/crop_pest_cpu/weights/best.pt</code>, refresh this page to enable inspections.
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Show setup commands", expanded=True):
        st.code(
            r".\.venv\Scripts\python.exe .\preprocessing\prepare_dataset.py"
            "\n"
            r".\.venv\Scripts\python.exe .\train_model.py",
            language="powershell",
        )

uploaded_files = st.file_uploader(
    "Drop crop images here or browse files",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    disabled=not model_ready,
    help="Every uploaded image is analyzed locally by the trained model.",
)

if "inspection_log" not in st.session_state:
    st.session_state.inspection_log = []
else:
    st.session_state.inspection_log = [
        {
            "ID": entry.get("ID", f"legacy-{index}"),
            "Time": entry.get("Time", ""),
            "Image": entry.get("Image", ""),
            "Crop": entry.get("Crop", "Not specified"),
            "Field": entry.get("Field", "Not specified"),
            "Detections": entry.get("Detections", 0),
            "Classes": entry.get("Classes", ""),
            "Average confidence": entry.get("Average confidence", ""),
            "Notes": entry.get("Notes", ""),
        }
        for index, entry in enumerate(st.session_state.inspection_log, start=1)
    ]

if uploaded_files and len(uploaded_files) > 1 and model_path is not None:
    model = load_model(str(model_path))
    cache = st.session_state.get("batch_result_cache", {})
    batch_results = []
    batch_rows = []
    batch_errors = []

    progress = st.progress(0, text="Preparing image inspection…")
    for image_index, uploaded_file in enumerate(uploaded_files, start=1):
        image_bytes = uploaded_file.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()
        result_key = (
            image_key,
            str(model_path),
            confidence,
            image_size,
        )
        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            batch_errors.append(f"{uploaded_file.name}: {error}")
            progress.progress(
                image_index / len(uploaded_files),
                text=f"Skipped unreadable image {image_index} of {len(uploaded_files)}",
            )
            continue

        try:
            result = cache.get(result_key)
            if result is None:
                with st.spinner(f"Inspecting {uploaded_file.name}…"):
                    prediction = model.predict(
                        image,
                        conf=confidence,
                        imgsz=image_size,
                        augment=False,
                        max_det=300,
                        verbose=False,
                    )[0]
                    annotated = prediction.plot()
                    annotated_image = Image.fromarray(annotated[:, :, ::-1])
                    detections = []
                    boxes = prediction.boxes
                    if boxes is not None:
                        for box in boxes:
                            class_id = int(box.cls.item())
                            class_name = str(model.names[class_id])
                            score = float(box.conf.item())
                            coordinates = [
                                round(float(value), 1) for value in box.xyxy[0].tolist()
                            ]
                            detections.append((class_name, score, coordinates))
                    result = (annotated_image, detections)
                    cache[result_key] = result

            annotated_image, detections = result
            batch_results.append(
                {
                    "file": uploaded_file,
                    "image": image,
                    "image_key": image_key,
                    "annotated": annotated_image,
                    "detections": detections,
                }
            )
            class_counts: dict[str, int] = {}
            for class_name, _, _ in detections:
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            batch_rows.append(
                {
                    "Image": uploaded_file.name,
                    "Objects detected": len(detections),
                    "Classes": ", ".join(sorted(class_counts)),
                    "Average confidence": (
                        f"{sum(score for _, score, _ in detections) / len(detections):.1%}"
                        if detections
                        else "—"
                    ),
                    "Visual priority": calculate_severity(detections)[0],
                }
            )
        except Exception as error:
            batch_errors.append(f"{uploaded_file.name}: {error}")

        progress.progress(
            image_index / len(uploaded_files),
            text=f"Inspected {image_index} of {len(uploaded_files)} images",
        )

    st.session_state.batch_result_cache = dict(list(cache.items())[-20:])
    progress.empty()

    if batch_errors:
        st.warning("Some images could not be inspected:\n\n" + "\n".join(batch_errors))

    if batch_results:
        total_detections = sum(len(item["detections"]) for item in batch_results)
        detected_images = sum(bool(item["detections"]) for item in batch_results)
        all_classes = {
            class_name
            for item in batch_results
            for class_name, _, _ in item["detections"]
        }
        st.markdown('<div class="section-heading">Batch inspection results</div>', unsafe_allow_html=True)
        st.warning(
            "The experimental model has limited validation recall. It may miss insects or "
            "mislabel them; only the 12 trained classes can be recognized. Review every photo "
            "and confirm findings in the field."
        )
        batch_metrics = st.columns(4)
        batch_metrics[0].metric("Images inspected", len(batch_results))
        batch_metrics[1].metric("Images with detections", detected_images)
        batch_metrics[2].metric("Objects detected", total_detections)
        batch_metrics[3].metric("Classes found", len(all_classes))

        overview_tab, photos_tab, export_tab = st.tabs(
            ["Batch overview", "Review every photo", "Export & field log"]
        )
        with overview_tab:
            st.dataframe(batch_rows, use_container_width=True, hide_index=True)
            aggregate_counts: dict[str, int] = {}
            for item in batch_results:
                for class_name, _, _ in item["detections"]:
                    aggregate_counts[class_name] = aggregate_counts.get(class_name, 0) + 1
            if aggregate_counts:
                chart_column, table_column = st.columns(2, gap="large")
                with chart_column:
                    st.markdown("**All detected insects by class**")
                    st.bar_chart(aggregate_counts, horizontal=True, color="#6ed39b")
                with table_column:
                    st.markdown("**Class totals across uploaded photos**")
                    st.dataframe(
                        [
                            {"Insect class": name, "Detections": count}
                            for name, count in sorted(aggregate_counts.items())
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("No trained insect classes were detected in this batch.")

        with photos_tab:
            selected_image = st.selectbox(
                "Choose a photo to review",
                options=list(range(len(batch_results))),
                format_func=lambda index: (
                    f"{batch_results[index]['file'].name} · "
                    f"{len(batch_results[index]['detections'])} detections"
                ),
                key="batch_image_filter",
            )
            item = batch_results[selected_image]
            st.caption(
                f"{item['image'].width} × {item['image'].height} px · "
                f"confidence threshold {confidence:.0%} · "
                f"visual priority {calculate_severity(item['detections'])[0]}"
            )
            image_columns = st.columns(2, gap="large")
            with image_columns[0]:
                st.markdown("**Original photo**")
                st.image(item["image"], use_container_width=True)
            with image_columns[1]:
                st.markdown("**AI detections**")
                st.image(item["annotated"], use_container_width=True)

            if item["detections"]:
                st.dataframe(
                    [
                        {
                            "Insect class": class_name,
                            "Confidence": f"{score:.1%}",
                            "Left": coordinates[0],
                            "Top": coordinates[1],
                            "Right": coordinates[2],
                            "Bottom": coordinates[3],
                        }
                        for class_name, score, coordinates in item["detections"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                for class_name in sorted({detection[0] for detection in item["detections"]}):
                    with st.expander(f"{class_name} · scouting guidance"):
                        guidance = pest_advice(class_name)
                        st.write(f"**First steps:** {guidance['do']}")
                        st.write(f"**Monitor:** {guidance['monitor']}")
                        st.write(f"**Avoid:** {guidance['avoid']}")
            else:
                st.info("No insects were detected above the selected confidence threshold.")

            photo_downloads = st.columns(2)
            photo_downloads[0].download_button(
                "Download this photo's annotated image",
                data=_image_to_bytes(item["annotated"], "JPEG"),
                file_name=f"{Path(item['file'].name).stem}_cropsight.jpg",
                mime="image/jpeg",
                key=f"batch-image-{item['image_key']}",
                use_container_width=True,
            )
            photo_report = build_report_html(
                item["annotated"],
                item["file"].name,
                item["detections"],
                crop_name,
                field_name,
                field_notes,
                confidence,
            )
            photo_downloads[1].download_button(
                "Download this photo's field report",
                data=photo_report,
                file_name=f"{Path(item['file'].name).stem}_field_report.html",
                mime="text/html",
                key=f"batch-report-{item['image_key']}",
                use_container_width=True,
            )

        with export_tab:
            batch_csv = StringIO()
            batch_writer = csv.writer(batch_csv)
            batch_writer.writerow(
                ["image", "insect_class", "confidence", "left", "top", "right", "bottom"]
            )
            for item in batch_results:
                for class_name, score, coordinates in item["detections"]:
                    batch_writer.writerow(
                        [item["file"].name, class_name, f"{score:.4f}", *coordinates]
                    )
            st.download_button(
                "Download all batch detections as CSV",
                data=batch_csv.getvalue().encode("utf-8-sig"),
                file_name="cropsight_batch_detections.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.markdown("**Field inspection log**")
            if st.button("Save all inspected photos to field log", key="save-batch-log"):
                saved_ids = {entry["ID"] for entry in st.session_state.inspection_log}
                saved_count = 0
                for item in batch_results:
                    detections = item["detections"]
                    class_counts = sorted({class_name for class_name, _, _ in detections})
                    inspection_id = hashlib.sha256(
                        (
                            f"{item['image_key']}|{crop_name}|{field_name}|"
                            f"{field_notes}|{confidence}"
                        ).encode("utf-8")
                    ).hexdigest()
                    if inspection_id in saved_ids:
                        continue
                    st.session_state.inspection_log.append(
                        {
                            "ID": inspection_id[:10],
                            "Time": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M"),
                            "Image": item["file"].name,
                            "Crop": crop_name,
                            "Field": field_name or "Not specified",
                            "Detections": len(detections),
                            "Classes": ", ".join(class_counts),
                            "Average confidence": (
                                f"{sum(score for _, score, _ in detections) / len(detections):.1%}"
                                if detections
                                else "0.0%"
                            ),
                            "Notes": field_notes,
                        }
                    )
                    saved_ids.add(inspection_id)
                    saved_count += 1
                st.toast(f"Saved {saved_count} photo(s) to this session's field log.")

            if st.session_state.inspection_log:
                st.dataframe(
                    st.session_state.inspection_log,
                    use_container_width=True,
                    hide_index=True,
                )
                log_buffer = StringIO()
                log_writer = csv.DictWriter(
                    log_buffer, fieldnames=st.session_state.inspection_log[0].keys()
                )
                log_writer.writeheader()
                log_writer.writerows(st.session_state.inspection_log)
                st.download_button(
                    "Download field log as CSV",
                    data=log_buffer.getvalue().encode("utf-8-sig"),
                    file_name="cropsight_field_log.csv",
                    mime="text/csv",
                    key="download-batch-field-log",
                )
                if st.button("Clear this session's field log", key="clear-batch-field-log"):
                    st.session_state.inspection_log = []
                    st.rerun()

        st.caption(
            "Lower confidence can reveal faint insects but also increases false positives. "
            "Confirm identification and crop damage before taking action."
        )

uploaded_file = uploaded_files[0] if uploaded_files and len(uploaded_files) == 1 else None
if uploaded_file is not None and model_path is not None:
    try:
        image_bytes = uploaded_file.getvalue()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"Unable to read this image. Please try a valid JPG, PNG or WEBP file. ({error})")
    else:
        image_key = hashlib.sha256(image_bytes).hexdigest()
        result_key = (image_key, str(model_path), confidence, image_size)
        if st.session_state.get("result_key") != result_key:
            try:
                with st.spinner("Inspecting image for insect activity…"):
                    model = load_model(str(model_path))
                    prediction = model.predict(
                        image,
                        conf=confidence,
                        imgsz=image_size,
                        augment=False,
                        max_det=300,
                        verbose=False,
                    )[0]
                    annotated = prediction.plot()
                    annotated_image = Image.fromarray(annotated[:, :, ::-1])
                    detections = []
                    boxes = prediction.boxes
                    if boxes is not None:
                        for box in boxes:
                            class_id = int(box.cls.item())
                            class_name = str(model.names[class_id])
                            score = float(box.conf.item())
                            coordinates = [
                                round(float(value), 1) for value in box.xyxy[0].tolist()
                            ]
                            detections.append((class_name, score, coordinates))
                    st.session_state.result_key = result_key
                    st.session_state.result_data = (annotated_image, detections)
            except Exception as error:
                st.error(f"Image analysis failed: {error}")
                st.stop()
        else:
            annotated_image, detections = st.session_state.result_data

        if st.session_state.get("result_key") == result_key:
            report_html = build_report_html(
                annotated_image,
                uploaded_file.name,
                detections,
                crop_name,
                field_name,
                field_notes,
                confidence,
            )
            st.markdown('<div class="section-heading">Inspection results</div>', unsafe_allow_html=True)
            st.warning(
                "Experimental model: validation recall was low, so insects may be missed and "
                "some labels may be wrong. Check the image and crop in person before acting."
            )
            st.markdown(
                f'<div class="section-note">Analyzed <strong>{uploaded_file.name}</strong>'
                f' · {image.width} × {image.height} px · confidence threshold {confidence:.0%}'
                f' · crop: {crop_name} · field: {field_name or "not specified"}</div>',
                unsafe_allow_html=True,
            )
            preview_columns = st.columns(2, gap="large")
            with preview_columns[0]:
                st.markdown("**Original image**")
                st.image(image, use_container_width=True)
            with preview_columns[1]:
                st.markdown("**AI detections**")
                st.image(annotated_image, use_container_width=True)

            if not detections:
                st.info("No insects were detected above this confidence threshold.")
                st.download_button(
                    "Download annotated image",
                    data=BytesIO(_image_to_bytes(annotated_image, "JPEG")),
                    file_name="cropsight_inspection.jpg",
                    mime="image/jpeg",
                )
                st.download_button(
                    "Download field inspection report",
                    data=report_html,
                    file_name="cropsight_field_report.html",
                    mime="text/html",
                )
            else:
                counts: dict[str, int] = {}
                class_scores: dict[str, list[float]] = {}
                for class_name, _, _ in detections:
                    counts[class_name] = counts.get(class_name, 0) + 1
                for class_name, score, _ in detections:
                    class_scores.setdefault(class_name, []).append(score)
                average_confidence = sum(score for _, score, _ in detections) / len(detections)

                metrics = st.columns(4)
                metrics[0].metric("Objects detected", len(detections))
                metrics[1].metric("Insect classes", len(counts))
                metrics[2].metric("Average confidence", f"{average_confidence:.0%}")
                metrics[3].metric("Image resolution", f"{image.width} × {image.height}")

                summary_tab, guidance_tab, export_tab = st.tabs(
                    ["Detection summary", "Scouting guidance", "Export & field log"]
                )
                with summary_tab:
                    selected_class = st.selectbox(
                        "Filter detections by class",
                        ["All classes", *sorted(counts)],
                        key="class_filter",
                    )
                    visible_detections = (
                        detections
                        if selected_class == "All classes"
                        else [
                            item for item in detections
                            if item[0] == selected_class
                        ]
                    )
                    visible_counts: dict[str, int] = {}
                    for class_name, _, _ in visible_detections:
                        visible_counts[class_name] = visible_counts.get(class_name, 0) + 1
                    chart_column, table_column = st.columns([1, 1.25], gap="large")
                    with chart_column:
                        st.markdown("**Detections by class**")
                        st.bar_chart(visible_counts, horizontal=True, color="#6ed39b")
                    with table_column:
                        st.markdown(f"**Class counts · {len(visible_detections)} shown**")
                        st.dataframe(
                            [
                                {"Insect class": name, "Detections": count}
                                for name, count in sorted(visible_counts.items())
                            ],
                            use_container_width=True,
                            hide_index=True,
                        )

                with guidance_tab:
                    st.caption(
                        "Image labels are suggestions, not confirmed diagnoses. Start with "
                        "inspection and non-chemical actions; seek local expert guidance."
                    )
                    for class_name, scores in sorted(
                        class_scores.items(),
                        key=lambda item: (-len(item[1]), item[0].lower()),
                    ):
                        average_class_score = sum(scores) / len(scores)
                        guidance = pest_advice(class_name)
                        with st.container(border=True):
                            title_column, stat_column = st.columns([3, 1])
                            with title_column:
                                st.markdown(f"### {class_name}")
                                st.caption("Potential visual match · verify in the field")
                            with stat_column:
                                st.metric("Seen in photo", f"{len(scores)}")
                            st.progress(
                                int(average_class_score * 100),
                                text=f"Average model confidence: {average_class_score:.0%}",
                            )
                            actions = st.columns(3)
                            with actions[0]:
                                st.markdown("**1 · First steps**")
                                st.write(guidance["do"])
                            with actions[1]:
                                st.markdown("**2 · Monitor**")
                                st.write(guidance["monitor"])
                            with actions[2]:
                                st.markdown("**3 · Avoid**")
                                st.write(guidance["avoid"])
                            with st.expander(f"View {class_name} box coordinates"):
                                for index, (detected_class, score, coordinates) in enumerate(
                                    detections, start=1
                                ):
                                    if detected_class == class_name:
                                        st.write(
                                            f"Detection {index} · {score:.0%} confidence · "
                                            f"left, top, right, bottom: {coordinates}"
                                        )

                with export_tab:
                    st.write(
                        "Download a portable report with the annotated image, field details, "
                        "detection summary, and safe scouting steps."
                    )
                    st.download_button(
                        "Download complete field report",
                        data=report_html,
                        file_name="cropsight_field_report.html",
                        mime="text/html",
                        use_container_width=True,
                    )
                    csv_buffer = StringIO()
                    writer = csv.writer(csv_buffer)
                    writer.writerow(["pest", "confidence", "left", "top", "right", "bottom"])
                    for class_name, score, coordinates in detections:
                        writer.writerow([class_name, f"{score:.4f}", *coordinates])
                    download_columns = st.columns(2)
                    download_columns[0].download_button(
                        "Download annotated image",
                        data=BytesIO(_image_to_bytes(annotated_image, "JPEG")),
                        file_name="cropsight_inspection.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )
                    download_columns[1].download_button(
                        "Download detections as CSV",
                        data=csv_buffer.getvalue().encode("utf-8-sig"),
                        file_name="cropsight_detections.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                    st.markdown("**Field inspection log**")
                    st.caption(
                        "Save a compact summary in this browser session. The log stays local "
                        "to this session and is cleared when it ends."
                    )
                    if st.button(
                        "Add this inspection to field log",
                        key=f"save-inspection-{image_key}",
                        use_container_width=True,
                    ):
                        inspection_id = hashlib.sha256(
                            (
                                f"{image_key}|{crop_name}|{field_name}|{field_notes}|{confidence}"
                            ).encode("utf-8")
                        ).hexdigest()
                        saved_ids = {
                            entry["ID"] for entry in st.session_state.inspection_log
                        }
                        if inspection_id not in saved_ids:
                            st.session_state.inspection_log.append(
                                {
                                    "ID": inspection_id[:10],
                                    "Time": datetime.now().astimezone().strftime(
                                        "%Y-%m-%d %H:%M"
                                    ),
                                    "Image": uploaded_file.name,
                                    "Crop": crop_name,
                                    "Field": field_name or "Not specified",
                                    "Detections": len(detections),
                                    "Classes": ", ".join(sorted(counts)),
                                    "Average confidence": f"{average_confidence:.1%}",
                                    "Notes": field_notes,
                                }
                            )
                            st.toast("Inspection saved to this session's field log.")
                        else:
                            st.info("This inspection is already in the field log.")
                    if st.session_state.inspection_log:
                        st.dataframe(
                            st.session_state.inspection_log,
                            use_container_width=True,
                            hide_index=True,
                        )
                        log_buffer = StringIO()
                        log_writer = csv.DictWriter(
                            log_buffer, fieldnames=st.session_state.inspection_log[0].keys()
                        )
                        log_writer.writeheader()
                        log_writer.writerows(st.session_state.inspection_log)
                        st.download_button(
                            "Download field log as CSV",
                            data=log_buffer.getvalue().encode("utf-8-sig"),
                            file_name="cropsight_field_log.csv",
                            mime="text/csv",
                            key="download-field-log",
                        )
                        if st.button("Clear this session's field log", key="clear-field-log"):
                            st.session_state.inspection_log = []
                            st.rerun()

                st.caption(
                    "Model confidence is an estimate, not a guarantee. Confirm identification "
                    "and crop damage; follow local agricultural guidance and product labels."
                )
