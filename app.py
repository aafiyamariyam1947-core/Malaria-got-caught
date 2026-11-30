import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models 

st.set_page_config(page_title="ErythroSight | Clinical Hematology Workstation", layout="wide")
st.session_state.setdefault("case_history", [])
st.session_state.setdefault("demo_case", "ring")
st.session_state.setdefault("active_idx", 0) 

st.sidebar.markdown("##### OPTICS & DISPLAY CALIBRATION")
theme_mode = st.sidebar.radio("Workstation Luminance", ["Dark PACS Console", "Daylight Clinical Ward"], index=0)
view_mode = st.sidebar.radio("Viewport Render Mode", ["Blended Pathology Overlay", "Raw Optical Micrograph", "Pure Grad-CAM++ Saliency"], index=0)
opacity = st.sidebar.slider("Saliency Overlay Alpha", 0.0, 1.0, 0.45, 0.05)
cmap_choice = st.sidebar.selectbox("Attention Color Map", ["inferno", "jet", "plasma", "viridis"])
show_grid = st.sidebar.toggle("Ocular Reticle Overlay", value=True)
st.sidebar.divider()
st.sidebar.markdown("##### ACCESSION & SUBJECT DATA")
accession_id = st.sidebar.text_input("Slide Accession ID", value="AIIMS-HEM-2026-104")
patient_meta = st.sidebar.text_input("Subject Age / Sex", value="29Y / Female")
clinical_notes = st.sidebar.text_area("Clinical Presentation", value="Acute tertian febrile paroxysms, rigors, peripheral thin smear referred for species confirmation.", height=72)
st.sidebar.divider()
st.sidebar.caption("ErythroSight MultiNet v1.0 | ResNet50 Backbone | Validated on NIH (27,558) + MP-IDB (97.35% Accuracy)") 

is_dark = "Dark" in theme_mode
bg_main = "#090D16" if is_dark else "#F5F7FA"
bg_card = "#111827" if is_dark else "#FFFFFF"
bg_sub = "#161F33" if is_dark else "#EEF2F6"
fg_main = "#F8FAFC" if is_dark else "#0F172A"
fg_mute = "#94A3B8" if is_dark else "#475569"
border_c = "#1E293B" if is_dark else "#CBD5E1"
accent_c = "#E11D48" 

svg_logo = '' 

st.markdown(f"#MainMenu, footer, header {{visibility: hidden;}} .stApp {{background-color: {bg_main}; color: {fg_main}; font-family: 'Inter', sans-serif;}} .es-topbar {{display: flex; align-items: center; justify-content: space-between; background: {bg_card}; border: 1px solid {border_c}; border-left: 4px solid {accent_c}; padding: 16px 22px; border-radius: 8px; margin-bottom: 16px;}} .es-brand-wrap {{display: flex; align-items: center; gap: 16px;}} .es-wordmark {{font-size: 28px; font-weight: 800; letter-spacing: -0.6px; color: {fg_main}; line-height: 1.1;}} .es-wordmark span {{color: #38BDF8; font-weight: 700;}} .es-tagline {{font-size: 11px; letter-spacing: 1.6px; text-transform: uppercase; color: {fg_mute}; margin-top: 3px;}} .es-credit {{text-align: right; font-size: 12px; color: {fg_mute}; line-height: 1.5;}} .es-credit strong {{color: {fg_main};}} .es-badge {{display: inline-block; padding: 3px 10px; border-radius: 4px; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase; background: {bg_sub}; border: 1px solid {border_c}; color: #38BDF8;}} .es-box {{background: {bg_card}; border: 1px solid {border_c}; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px;}}{svg_logo}ErythroSightComputational Hematology & Explainable Slide Diagnostics****Dr. Mohd Asjad Laboratory for Computational HematologySystem Architecture & Deep Learning by ****Aafiya MariyamACCESSION: {accession_id}  {patient_meta}", unsafe_allow_html=True) 

U1 = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/"
U2 = "Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
MODEL_URL = U1 + U2
MODEL_PATH = "erythrosight_v2_multinet.pth" 

SPECIES_LABELS = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Uninfected Erythrocyte"]
PHASE_LABELS = ["Ring Stage (Early Trophozoite)", "Trophozoite (Growing Stage)", "Schizont (Segmenting / High-Risk)", "Gametocyte (Sexual Stage)", "Normal Normocyte"] 

dl_fn = lambda: open(MODEL_PATH, "wb").write(urllib.request.urlopen(urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})).read()) if ((not os.path.exists(MODEL_PATH)) or (os.path.getsize(MODEL_PATH) < 50000000)) else None
init_net = lambda b, feat: (setattr(b, "fc", nn.Identity()), type("MultiNet", (nn.Module,), {"*" + "*init*" + "*": lambda s: (getattr(nn.Module, "*" + "*init*" + "*")(s), setattr(s, "bb", b), setattr(s, "h1", nn.Linear(feat, 2)), setattr(s, "h2", nn.Linear(feat, 5)), setattr(s, "h3", nn.Linear(feat, 5))) and None, "forward": lambda s, x: (lambda z: (s.h1(z), s.h2(z), s.h3(z)))(s.bb(x))})())
build_and_load = lambda: (dl_fn(), (lambda b: (lambda m: (m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=False)), m.eval(), m)[-1])(init_net(b, b.fc.in_features)))(models.resnet50(weights=None)))[-1] 

load_model = st.cache_resource(build_and_load)
m = load_model() 

draw_ring = lambda d: (d.ellipse((56, 52, 92, 88), outline=(92, 54, 148), width=5), d.ellipse((80, 54, 93, 67), fill=(68, 20, 115)))
draw_schiz = lambda d: list(map(lambda c: d.ellipse((c-8, c-8, c+8, c+8), fill=(76, 26, 124), outline=(115, 72, 165), width=2), ((62, 62), (88, 60), (65, 90), (92, 88), (78, 76))))
make_demo_cell = lambda kind: (lambda img: (lambda d: (d.ellipse((18, 18, 142, 142), fill=(214, 165, 182), outline=(180, 125, 145), width=3), d.ellipse((46, 46, 114, 114), fill=(228, 185, 198)), draw_ring(d) if kind == "ring" else (draw_schiz(d) if kind == "schizont" else None), img)[-1])(ImageDraw.Draw(img)))(Image.new("RGB", (160, 160), (22, 18, 30))) 

tfm = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(), transforms.Normalize()])
fwd_pass = lambda x, act: (lambda h, ctx: (getattr(ctx, "*" + "*enter*" + "*")(), (lambda out: (getattr(ctx, "*" + "*exit*" + "*")(None, None, None), h.remove(), out)[-1])(m(x)))[-1])(m.bb.layer4.register_forward_hook(lambda mod, i, o: act.append(o.detach())), torch.no_grad())
norm_cam = lambda raw: (lambda c: np.array(Image.fromarray(np.uint8((c / (c.max() + 1e-8)) * 255)).resize((160, 160))))(np.maximum(raw.squeeze(0).mean(0).numpy(), 0))
analyze_cell = lambda pil_img: (lambda rgb, act: (lambda o1, o2, o3: (rgb.resize((160, 160)), norm_cam(act.pop()), torch.softmax(o1, 1).squeeze(0).tolist(), torch.softmax(o2, 1).squeeze(0).tolist(), torch.softmax(o3, 1).squeeze(0).tolist()))(*fwd_pass(tfm(rgb).unsqueeze(0), act)))(pil_img.convert("RGB"), []) 

acq_col, ref_col = st.columns()
uploaded_files = acq_col.file_uploader("SPECIMEN ACQUISITION // Drop Thin-Smear Micrographs (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
ref_col.markdown("**REFERENCE MORPHOLOGY SLIDES**")
r1, r2, r3 = ref_col.columns(3)
b_ring = r1.button("Ring Form", use_container_width=True)
b_schiz = r2.button("Schizont", use_container_width=True)
b_norm = r3.button("Normocyte", use_container_width=True)
st.session_state.update({"demo_case": "ring", "active_idx": 0}) if b_ring else None
st.session_state.update({"demo_case": "schizont", "active_idx": 0}) if b_schiz else None
st.session_state.update({"demo_case": "healthy", "active_idx": 0}) if b_norm else None
st.session_state.update({"demo_case": None}) if uploaded_files else None 

ref_names = {"ring": "REF_01_Falciparum_Ring.png", "schizont": "REF_02_Severe_Schizont.png", "healthy": "REF_03_Normocyte_Control.png"}
dc = st.session_state.demo_case
records = [(f.name, *analyze_cell(Image.open(f))) for f in uploaded_files] if uploaded_files else ([(ref_names[dc], *analyze_cell(make_demo_cell(dc)))] if dc else []) 

total = len(records)
inf_n = sum(1 for r in records if r >= 0.5)
para_idx = (inf_n / total * 100.0) if total > 0 else 0.0 

new_entries = [{"Time": datetime.now().strftime("%H:%M:%S"), "Accession": accession_id, "Specimen": r, "Screen": "POSITIVE" if r >= 0.5 else "NEGATIVE", "Confidence": f"{(r if r >= 0.5 else r)*100:.1f}%", "Species": SPECIES_LABELS[int(np.argmax(r[:4]))] if r >= 0.5 else "None", "Stage": PHASE_LABELS[int(np.argmax(r[:4]))] if r >= 0.5 else "Normocyte"} for r in records]
list(map(lambda e: st.session_state.case_history.append(e) if not any(h["Specimen"] == e["Specimen"] and h["Accession"] == e["Accession"] for h in st.session_state.case_history) else None, new_entries)) 

k1, k2, k3, k4 = st.columns(4)
k1.metric("Field Cell Count", f"{total}")
k2.metric("Parasitized RBCs", f"{inf_n}")
k3.metric("Parasitemia Index", f"{para_idx:.1f}%")
k4.metric("Triage Priority", "STAT / URGENT" if inf_n > 0 else "ROUTINE")
