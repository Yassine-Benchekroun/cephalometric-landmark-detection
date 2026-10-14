import os
import cv2
import numpy as np
import torch
import streamlit as st
from PIL import Image

import model_trainer
import diagnostic_math
import visual_renderer


# Page configuration
st.set_page_config(
    page_title="Cephalometric Landmark & Steiner Analysis",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Medical CSS Theme
st.markdown("""
    <style>
    /* Dark Medical Background */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Styling */
    .main-title {
        color: #00f0ff;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1.0rem;
        margin-bottom: 1.5rem;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: #00f0ff;
        transform: translateY(-2px);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00f0ff;
        margin-top: 0.4rem;
    }

    /* Diagnosis Badges */
    .badge-class-1 {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid #10b981;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-class-2 {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid #f59e0b;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    .badge-class-3 {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid #ef4444;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """
    Loads EfficientNet-B4 architecture and pre-trained weights if available.
    Sets DEMO_MODE=True if weights fail to load.
    """
    demo_mode = False
    model = model_trainer.build_model()

    weights_path = "model_weights.pth"
    if os.path.exists(weights_path):
        try:
            model.load_state_dict(torch.load(weights_path, map_location="cpu"))
            model.eval()
        except Exception as e:
            demo_mode = True
    else:
        demo_mode = True

    return model, demo_mode


def main():
    st.markdown('<div class="main-title">🩺 Cephalometric Landmark & Steiner Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Automated AI Landmark Detection & Orthodontic Diagnostic System</div>', unsafe_allow_html=True)

    # Load Model
    model, demo_mode = load_model()

    # Sidebar Information
    with st.sidebar:
        st.header("⚙️ System Status")
        if demo_mode:
            st.warning("⚠️ **Demo Mode Active**\nModel weights not found or failed to load. Displaying baseline reference coordinates.")
        else:
            st.success("✅ **AI Model Ready**\nLoaded `model_weights.pth` successfully.")

        st.markdown("---")
        st.markdown(r"""
        ### 📌 Landmark Reference
        - **S (Sella)**: Center of Sella Turcica
        - **N (Nasion)**: Anterior point of frontonasal suture
        - **A (Subspinale)**: Deepest concavity of maxilla
        - **B (Supramentale)**: Deepest concavity of mandible
        
        ### 📐 Steiner Norms
        - **Class I**: $0^\circ \le ANB \le 4^\circ$
        - **Class II**: $ANB > 4^\circ$ (Maxillary protrusion)
        - **Class III**: $ANB < 0^\circ$ (Mandibular protrusion)
        """)

    # File Uploader
    uploaded_file = st.file_uploader(
        "Upload Cephalometric X-ray Image",
        type=["bmp", "jpg", "jpeg", "png"],
        help="Upload a lateral cephalometric X-ray image for landmark detection."
    )

    if uploaded_file is not None:
        # Load and convert image to RGB
        pil_img = Image.open(uploaded_file).convert("RGB")
        resized_img = pil_img.resize((512, 512), Image.BILINEAR)
        img_np_uint8 = np.array(resized_img, dtype=np.uint8)

        if not demo_mode:
            # Normalize image to tensor [1, 3, 512, 512] in range [0.0, 1.0]
            img_np_float = img_np_uint8.astype(np.float32) / 255.0
            tensor_img = torch.from_numpy(img_np_float).permute(2, 0, 1).unsqueeze(0)

            # Predict 38 normalized coordinates [0.0, 1.0]
            model.eval()
            with torch.no_grad():
                output_coords = model(tensor_img).squeeze(0).numpy()

            # CRITICAL: Multiply network output values by 512 to convert to pixel coordinates
            coords_pixels = output_coords * 512.0

            # Extract S(0,1), N(2,3), A(8,9), B(10,11)
            coords_dict = {
                'S': (float(coords_pixels[0]), float(coords_pixels[1])),
                'N': (float(coords_pixels[2]), float(coords_pixels[3])),
                'A': (float(coords_pixels[8]), float(coords_pixels[9])),
                'B': (float(coords_pixels[10]), float(coords_pixels[11]))
            }
        else:
            # Fallback realistic coordinates for demo mode
            coords_dict = {
                'S': (210.0, 175.0),
                'N': (360.0, 165.0),
                'A': (335.0, 285.0),
                'B': (315.0, 355.0)
            }

        # Calculate Steiner Analysis & Render Visual Overlay
        analysis_result = diagnostic_math.calculate_steiner_analysis(coords_dict)
        rendered_overlay = visual_renderer.draw_overlay(img_np_uint8, coords_dict)

        # Layout: Main view with Image on Left, Metrics on Right
        col_img, col_metrics = st.columns([3, 2])

        with col_img:
            st.subheader("🖼️ Visual Landmark Overlay")
            st.image(rendered_overlay, caption="Steiner Analysis Lines: S-N (Green), N-A (Green), N-B (Blue)", use_container_width=True)

        with col_metrics:
            st.subheader("📊 Steiner Cephalometric Metrics")

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">SNA Angle</div>
                    <div class="metric-value">{analysis_result['SNA']:.2f}°</div>
                </div>
                """, unsafe_allow_html=True)
            with m_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">SNB Angle</div>
                    <div class="metric-value">{analysis_result['SNB']:.2f}°</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            m_col3, m_col4 = st.columns(2)
            with m_col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">ANB Angle</div>
                    <div class="metric-value">{analysis_result['ANB']:.2f}°</div>
                </div>
                """, unsafe_allow_html=True)

            with m_col4:
                cls = analysis_result['Class']
                badge_class = "badge-class-1" if cls == "Class I" else ("badge-class-2" if cls == "Class II" else "badge-class-3")
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Diagnosis</div>
                    <div style="margin-top: 0.4rem;">
                        <span class="{badge_class}">{cls}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")
            st.subheader("📍 Extracted Landmark Coordinates (Pixels)")
            for pt_name, (x, y) in coords_dict.items():
                st.text(f"{pt_name}: ({x:.1f}, {y:.1f})")


if __name__ == "__main__":
    main()
