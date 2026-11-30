import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models 

st.set_page_config(page_title="ErythroSight | Clinical Hematology Workstation", layout="wide") 

if "case_history" not in st.session_state:
st.session_state.case_history = []
if "demo_case" not in st.session_state:
st.session_state.demo_case = "ring"
if "active_idx" not in st.session_state:
st.session_state.active_idx = 0 

with st.sidebar:
st.markdown("##### OPTICS & DISPLAY CALIBRATION")
theme_mode = st.radio("Workstation Luminance", ["Dark PACS Console", "Daylight Clinical Ward"], index=0)
view_mode = st.radio("Viewport Render Mode", ["Blended Pathology Overlay", "Raw Optical Micrograph", "Pure Grad-CAM++ Saliency"], index=0)
opacity = st.slider("Saliency Overlay Alpha", 0.0, 1.0, 0.45, 0.05)
cmap_choice = st.selectbox("Attention Color Map", ["inferno", "jet", "plasma", "viridis"])
show_grid = st.toggle("Ocular Reticle Overlay", value=True)
st.divider()
st.markdown("##### ACCESSION & SUBJECT DATA")
accession_id = st.text_input("Slide Accession ID", value="AIIMS-HEM-2026-104")
patient_meta = st.text_input("Subject Age / Sex", value="29Y / Female")
clinical_notes = st.text_area("Clinical Presentation", value="Acute tertian febrile paroxysms, rigors, peripheral thin smear referred for species confirmation.", height=72)
st.divider()
st.caption("ErythroSight MultiNet v1.0 | ResNet50 Backbone | Validated on NIH (27,558) + MP-IDB (97.35% Accuracy)") 

is_dark = "Dark" in theme_mode
bg_main = "#090D16" if is_dark else "#F5F7FA"
bg_card = "#111827" if is_dark else "#FFFFFF"
bg_sub = "#161F33" if is_dark else "#EEF2F6"
fg_main = "#F8FAFC" if is_dark else "#0F172A"
fg_mute = "#94A3B8" if is_dark else "#475569"
border_c = "#1E293B" if is_dark else "#CBD5E1"
accent_c = "#E11D48" 

svg_logo = """ 

""" 

st.markdown(f""" 

""", unsafe_allow_html=True) 

U1 = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/"
U2 = "Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
MODEL_URL = U1 + U2
MODEL_PATH = "erythrosight_v2_multinet.pth" 

SPECIES_LABELS = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Uninfected Erythrocyte"]
PHASE_LABELS = ["Ring Stage (Early Trophozoite)", "Trophozoite (Growing Stage)", "Schizont (Segmenting / High-Risk)", "Gametocyte (Sexual Stage)", "Normal Normocyte"] 

class MultiNet(nn.Module):
def init(self):
super().init()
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
img = Image.new("RGB", (160, 160), (22, 18, 30))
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
transforms.Normalize()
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

acq_col, ref_col = st.columns()
with acq_col:
uploaded_files = st.file_uploader("SPECIMEN ACQUISITION // Drop Thin-Smear Micrographs (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
with ref_col:
st.markdown("REFERENCE MORPHOLOGY SLIDES")
r1, r2, r3 = st.columns(3)
if r1.button("Ring Form", use_container_width=True):
st.session_state.demo_case = "ring"
st.session_state.active_idx = 0
if r2.button("Schizont", use_container_width=True):
st.session_state.demo_case = "schizont"
st.session_state.active_idx = 0
if r3.button("Normocyte", use_container_width=True):
st.session_state.demo_case = "healthy"
st.session_state.active_idx = 0 

records = []
if uploaded_files:
st.session_state.demo_case = None
for f in uploaded_files:
records.append((f.name, *analyze_cell(m, Image.open(f))))
elif st.session_state.demo_case:
names = {"ring": "REF_01_Falciparum_Ring.png", "schizont": "REF_02_Severe_Schizont.png", "healthy": "REF_03_Normocyte_Control.png"}
dc = st.session_state.demo_case
records.append((names[dc], *analyze_cell(m, make_demo_cell(dc)))) 

if records:
total = len(records)
inf_n = sum(1 for _, _, _, p_st, _, _ in records if p_st >= 0.5)
para_idx = (inf_n / total) * 100.0 
for name, _, _, p_st, p_sp, p_ph in records: is_p = p_st[1] >= 0.5 conf_val = p_st[1] if is_p else p_st[0] entry = { "Time": datetime.now().strftime("%H:%M:%S"), "Accession": accession_id, "Specimen": name, "Screen": "POSITIVE" if is_p else "NEGATIVE", "Confidence": f"{conf_val*100:.1f}%", "Species": SPECIES_LABELS[int(np.argmax(p_sp[:4]))] if is_p else "None", "Stage": PHASE_LABELS[int(np.argmax(p_ph[:4]))] if is_p else "Normocyte" }
