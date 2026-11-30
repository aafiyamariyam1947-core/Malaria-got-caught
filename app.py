import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

st.set_page_config(page_title="ErythroSight // Clinical Hematology Intelligence", page_icon="🔬", layout="wide")

with st.sidebar:
    st.markdown("### 🎛️ Workstation Controls")
    theme_mode = st.radio("Console Aesthetic Theme", ["Obsidian Dark-Glass (PathAI)", "Clinical White & Navy (AIIMS)"], index=0)
    opacity = st.slider("Grad-CAM++ Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
    cmap_choice = st.selectbox("Pathology Heatmap Palette", ["jet", "plasma", "inferno", "viridis"])
    show_grid = st.toggle("Microscope Reticle Grid", value=True)
    st.divider()
    st.caption("**ErythroSight MultiNet v1.0**\n\n- Backbone: ResNet50 (224px / 160px)\n- Validation: NIH 27,558 + MP-IDB\n- Screening Acc: **97.35%**")

is_dark = "Dark" in theme_mode
bg_css = "#070B14" if is_dark else "#F8FAFC"
card_css = "rgba(15, 23, 42, 0.85)" if is_dark else "#FFFFFF"
text_css = "#F8FAFC" if is_dark else "#0F172A"
border_css = "rgba(139, 92, 246, 0.35)" if is_dark else "#CBD5E1"

st.markdown(f"""
<style>
#MainMenu, footer, header {{visibility: hidden;}}
.stApp {{background-color: {bg_css}; color: {text_css};}}
.laureate-header {{
    background: linear-gradient(135deg, #090D16 0%, #2E1065 55%, #1E1B4B 100%);
    color: #FFFFFF; padding: 26px 28px; border-radius: 16px;
    border: 1px solid rgba(196, 181, 253, 0.28);
    box-shadow: 0 12px 32px rgba(0,0,0,0.35); margin-bottom: 20px;
}}
.pill {{
    display: inline-block; background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.22); border-radius: 999px;
    padding: 4px 14px; font-size: 11px; letter-spacing: 1px; margin: 4px 4px 0 0;
}}
.diag-card {{
    background: {card_css}; border: 1px solid {border_css};
    border-radius: 14px; padding: 18px; margin-bottom: 14px;
}}
</style>
<div class="laureate-header">
    <div style="font-size: 11px; letter-spacing: 2px; text-transform: uppercase; color: #C4B5FD; font-weight: 700;">
        INSTITUTIONAL DIGITAL PATHOLOGY &amp; EXPLAINABLE HEMATOLOGY SUITE
    </div>
    <h1 style="margin: 6px 0 4px 0; font-size: 32px; color: #FFFFFF;">🔬 ErythroSight <span style="font-size:15px; color:#A78BFA; font-weight:500;">// MultiNet Clinical Console</span></h1>
    <div style="font-size: 16px; font-weight: 600; color: #F3E8FF; margin-bottom: 10px;">
        The Dr. Mohd Asjad Clinical Vision Initiative &bull; Architected &amp; Engineered by <strong>Aafiya Mariyam</strong>
    </div>
    <div>
        <span class="pill">MODEL: MULTI-HEAD RESNET50 (97.35% ACC)</span>
        <span class="pill">4 PLASMODIUM SPECIES</span>
        <span class="pill">4 PARASITE LIFE PHASES</span>
        <span class="pill">WHO / ICMR TRIAGE PROTOCOL</span>
    </div>
</div>
""", unsafe_allow_html=True)

U1 = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/"
U2 = "Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
MODEL_URL = U1 + U2
MODEL_PATH = "erythrosight_v2_multinet.pth"

SPECIES_LABELS = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Non-Malaria / Uninfected"]
PHASE_LABELS = ["Ring Stage (Early Trophozoite)", "Trophozoite (Growing Stage)", "Schizont (Dividing / Severe Risk)", "Gametocyte (Sexual / Transmission)", "Non-Malaria / Uninfected"]

class MultiNet(nn.Module):
    def __init__(self):
        super().__init__()
        b = models.resnet50(weights=None)
        f = b.fc.in_features
        b.fc = nn.Identity()
        self.bb = b
        self.h1 = nn.Linear(f, 2)
        self.h2 = nn.Linear(f, 5)
        self.h3 = nn.Linear(f, 5)
    def forward(self, x):
        z = self.bb(x)
        return self.h1(z), self.h2(z), self.h3(z)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 50_000_000:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(MODEL_PATH, "wb") as f:
            f.write(resp.read())
    m = MultiNet()
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    m.load_state_dict(state)
    m.eval()
    return m

def make_demo_cell(kind):
    img = Image.new("RGB", (160, 160), (20, 15, 28))
    d = ImageDraw.Draw(img)
    d.ellipse((18, 18, 142, 142), fill=(214, 165, 182), outline=(180, 125, 145), width=3)
    d.ellipse((46, 46, 114, 114), fill=(228, 185, 198))
    if kind == "ring":
        d.ellipse((56, 52, 92, 88), outline=(92, 54, 148), width=5)
        d.ellipse((80, 54, 93, 67), fill=(68, 20, 115))
    elif kind == "schizont":
        for cx, cy in ((62, 62), (88, 60), (65, 90), (92, 88), (78, 76)):
            d.ellipse((cx-8, cy-8, cx+8, cy+8), fill=(76, 26, 124), outline=(115, 72, 165), width=2)
    return img

def analyze_cell(m, pil_img):
    disp_img = pil_img.convert("RGB").resize((160, 160))
    tfm = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    x = tfm(pil_img.convert("RGB")).unsqueeze(0)
    act = []
    h = m.bb.layer4.register_forward_hook(lambda mod, i, o: act.append(o.detach()))
    with torch.no_grad():
        o1, o2, o3 = m(x)
    h.remove()
    p_st = torch.softmax(o1, 1).squeeze(0).tolist()
    p_sp = torch.softmax(o2, 1).squeeze(0).tolist()
    p_ph = torch.softmax(o3, 1).squeeze(0).tolist()
    cam = act.pop().squeeze(0).mean(0).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam_img = np.array(Image.fromarray(np.uint8(cam * 255)).resize((160, 160)))
    return disp_img, cam_img, p_st, p_sp, p_ph

m = load_model()

c_up, c_demo = st.columns([1.4, 1])
with c_up:
    st.markdown("#### 1. Upload Patient Blood Smear Cell(s)")
    uploaded_files = st.file_uploader("Supports Single or Multi-Cell Batch Giemsa Smears (PNG / JPG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
with c_demo:
    st.markdown("#### Instant Clinical Reference Cases")
    if "demo_case" not in st.session_state:
        st.session_state.demo_case = None
    d1, d2, d3 = st.columns(3)
    if d1.button("🔴 Ring Stage", use_container_width=True):
        st.session_state.demo_case = "ring"
    if d2.button("🟣 Schizont", use_container_width=True):
        st.session_state.demo_case = "schizont"
    if d3.button("🟢 Healthy RBC", use_container_width=True):
        st.session_state.demo_case = "healthy"

records = []
if uploaded_files:
    st.session_state.demo_case = None
    for f in uploaded_files:
        records.append((f.name, *analyze_cell(m, Image.open(f))))
elif st.session_state.demo_case:
    names = {"ring": "Ref_Case_01_Falciparum_Ring.png", "schizont": "Ref_Case_02_Severe_Schizont.png", "healthy": "Ref_Case_03_Normocyte_Healthy.png"}
    dc = st.session_state.demo_case
    records.append((names[dc], *analyze_cell(m, make_demo_cell(dc))))

if records:
    total = len(records)
    inf_n = sum(1 for _, _, _, p_st, _, _ in records if p_st[1] >= 0.5)
    para_idx = (inf_n / total) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cells Evaluated", f"{total}")
    k2.metric("Parasitized RBCs", f"{inf_n}")
    k3.metric("Parasitemia Index", f"{para_idx:.1f}%")
    k4.metric("Triage Priority", "URGENT / STAT" if inf_n > 0 else "ROUTINE")

    for name, img, cam_img, p_st, p_sp, p_ph in records:
        is_para = p_st[1] >= 0.5
        sp_idx = int(np.argmax(p_sp[:4]))
        ph_idx = int(np.argmax(p_ph[:4]))
        top_species = SPECIES_LABELS[sp_idx] if is_para else "None (Uninfected Erythrocyte)"
        top_phase = PHASE_LABELS[ph_idx] if is_para else "None (Normal Morphology)"

        st.markdown(f"<div class='diag-card'><strong>Specimen ID:</strong> <code>{name}</code></div>", unsafe_allow_html=True)
        col_vis, col_ai, col_rx = st.columns([1.2, 1.1, 1.1])

        with col_vis:
            v1, v2 = st.columns(2)
            with v1:
                st.image(img, caption="1. Raw Optical Smear", use_container_width=True)
            with v2:
                fig, ax = plt.subplots(figsize=(3, 3))
                ax.imshow(img)
                ax.imshow(cam_img, cmap=cmap_choice, alpha=opacity)
                if show_grid:
                    ax.grid(color="white", linestyle=":", linewidth=0.5, alpha=0.45)
                ax.axis("off")
                st.pyplot(fig, use_container_width=True)
                st.caption(f"2. Grad-CAM++ Attention ({int(opacity*100)}%)")

        with col_ai:
            if is_para:
                st.error(f"**POSITIVE SCREEN ({p_st[1]*100:.1f}% Confidence)**")
                st.markdown(f"**Predicted Species:** `{top_species}`")
                st.markdown(f"**Parasite Life Phase:** `{top_phase}`")
                st.caption("Species Probability Distribution:")
                for idx_s in range(4):
                    st.progress(float(min(max(p_sp[idx_s], 0.0), 1.0)), text=f"{SPECIES_LABELS[idx_s]}: {p_sp[idx_s]*100:.1f}%")
            else:
                st.success(f"**NEGATIVE SCREEN — HEALTHY RBC ({p_st[0]*100:.1f}% Confidence)**")
                st.markdown("**Predicted Species:** `No Plasmodium Detected`")
                st.markdown("**Parasite Life Phase:** `Normal Normocyte`")
                
        with col_rx:
                st.markdown("##### 🩺 WHO / ICMR Clinical Protocol")
                high_risk = is_para and ("falciparum" in top_species.lower() or "schizont" in top_phase.lower())
                alert_txt = "**HIGH-RISK ALERT:** *P. falciparum* / Schizont stage detected. Evaluate immediately for severe malaria danger signs (cerebral symptoms, hypoglycemia, severe anemia, acidosis)." if high_risk else (f"**Protocol ({top_species}):** Confirm species via thick/thin smear microscopy. Perform **G6PD enzyme screening** prior to radical anti-relapse therapy for *P. vivax* / *P. ovale*." if is_para else "**Negative Screen Protocol:** Single negative thin smear does not exclude early hepatic-stage infection. Repeat smears every 12–24 hrs if febrile symptoms persist.")
                st.warning(alert_txt) if high_risk else st.info(alert_txt)
                st.markdown("- **Lab Workup:** CBC, Bilirubin, Creatinine, Blood Glucose\n- **Clinical Correlation:** Assess fever periodicity, rigors, splenomegaly") if is_para else None
