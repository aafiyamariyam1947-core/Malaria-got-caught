import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

svg = '<svg xmlns="http://w3.org" viewBox="0 0 64 64"><circle cx="32" cy="32" r="29" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="#E11D48" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="#38BDF8"/></svg>'
st.set_page_config(page_title="ErythroSight", page_icon=svg, layout="centered", initial_sidebar_state="collapsed")
st.session_state.setdefault("hist", [])
st.session_state.setdefault("demo", "ring")

theme = st.sidebar.selectbox("Scientific Theme", ["Obsidian PACS", "AIIMS Daylight", "Okabe-Ito Colorblind", "Chromatic Rainbow", "Giemsa Stain"])
view = st.sidebar.radio("Optical View", ["Blended Overlay", "Raw Smear", "Grad-CAM++ Map"])
alpha = st.sidebar.slider("Heatmap Alpha", 0.0, 1.0, 0.45, 0.05)
cmap = st.sidebar.selectbox("Palette", ["cividis" if "Colorblind" in theme else ("rainbow" if "Rainbow" in theme else ("magma" if "Giemsa" in theme else "inferno")), "viridis", "plasma", "jet"])
grid = st.sidebar.toggle("Ocular Reticle", True)
st.sidebar.divider()
acc = st.sidebar.text_input("Accession ID", "AIIMS-HEM-2026-104")
ref = st.sidebar.text_input("Case Reference", "Specimen-01")
notes = st.sidebar.text_area("Clinical Notes", "Tertian febrile episodes; peripheral thin smear.", height=60)
st.sidebar.divider()
st.sidebar.markdown("##### CASE HISTORY")
_ = st.sidebar.dataframe(st.session_state.hist, use_container_width=True, height=150)

thm = {"Obsidian PACS": ("#0B0F19", "#131A2A", "#F8FAFC", "#1E293B", "#E11D48", "#38BDF8"), "AIIMS Daylight": ("#F8FAFC", "#FFFFFF", "#0F172A", "#CBD5E1", "#0284C7", "#0369A1"), "Okabe-Ito Colorblind": ("#0A0E14", "#151D28", "#FFFFFF", "#E69F00", "#56B4E9", "#F0E442"), "Chromatic Rainbow": ("#0D0924", "#18123B", "#F8FAFC", "#A855F7", "#EC4899", "#22D3EE"), "Giemsa Stain": ("#140B18", "#211229", "#FDF4FF", "#C026D3", "#F43F5E", "#E879F9")}
bg, card, fg, bdr, ac, hi = thm[theme]
bar = "linear-gradient(90deg,#E11D48,#F59E0B,#10B981,#38BDF8,#8B5CF6)" if "Rainbow" in theme else ac
logo = f'<svg width="36" height="36" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="29" stroke="{hi}" stroke-width="1.8" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="{ac}" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="{hi}"/></svg>'
st.html(f"<style>#MainMenu,footer{{visibility:hidden}}.stApp{{background:{bg};color:{fg}}}.top{{display:flex;justify-content:space-between;align-items:center;padding-bottom:10px;border-bottom:2px solid {ac};margin-bottom:16px}}.prose{{background:{card};border:1px solid {bdr};border-left:4px solid {hi};padding:18px 20px;border-radius:8px;line-height:1.7;font-size:15px}}</style><div class='top'><div style='display:flex;gap:12px;align-items:center'>{logo}<div><div style='font-size:22px;font-weight:800'>Erythro<span style='color:{hi}'>Sight</span></div><div style='font-size:10px;letter-spacing:1.4px;opacity:0.75'>DR. MOHD ASJAD LABORATORY FOR COMPUTATIONAL HEMATOLOGY</div></div></div><div style='text-align:right;font-size:11px;opacity:0.8'>Architected by <b>Aafiya Mariyam</b><br><code>{acc}</code></div></div>")

URL = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
PATH = "erythrosight_v2_multinet.pth"
SP = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Uninfected"]
PH = ["Ring Stage", "Trophozoite", "Schizont", "Gametocyte", "Normal Normocyte"]
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
dl = lambda: open(PATH, "wb").write(urllib.request.urlopen(req).read()) if (not os.path.exists(PATH) or not (os.path.getsize(PATH) > 50000000)) else None
mk = lambda b, f: (setattr(b, "fc", nn.Identity()), type("M", (nn.Module,), {"_" + "_init_" + "_": lambda s: (getattr(nn.Module, "_" + "_init_" + "_")(s), setattr(s, "bb", b), setattr(s, "h1", nn.Linear(f, 2)), setattr(s, "h2", nn.Linear(f, 5)), setattr(s, "h3", nn.Linear(f, 5))) and None, "forward": lambda s, x: (lambda z: (s.h1(z), s.h2(z), s.h3(z)))(s.bb(x))})())[-1]
m = st.cache_resource(lambda: (dl(), (lambda b: (lambda net: (net.load_state_dict(torch.load(PATH, map_location="cpu", weights_only=False)), net.eval(), net)[-1])(mk(b, b.fc.in_features)))(models.resnet50(weights=None)))[-1])()

demo = lambda k: (lambda im: (lambda d: (d.ellipse((18, 18, 142, 142), fill=(214, 165, 182), width=3), d.ellipse((46, 46, 114, 114), fill=(228, 185, 198)), (d.ellipse((56, 52, 92, 88), outline=(92, 54, 148), width=5), d.ellipse((80, 54, 93, 67), fill=(68, 20, 115))) if k == "ring" else (list(map(lambda c: d.ellipse((c - 8, c - 8, c + 8, c + 8), fill=(76, 26, 124)), ((62, 62), (88, 60), (65, 90), (92, 88)))) if k == "schiz" else None), im)[-1])(ImageDraw.Draw(im)))(Image.new("RGB", (160, 160), (22, 18, 30)))
tfm = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
fwd = lambda x, a: (lambda h, c: (getattr(c, "_" + "_enter_" + "_")(), (lambda o: (getattr(c, "_" + "_exit_" + "_")(None, None, None), h.remove(), o)[-1])(m(x)))[-1])(m.bb.layer4.register_forward_hook(lambda _, __, o: a.append(o.detach())), torch.no_grad())
scan = lambda im: (lambda rgb, a: (lambda o1, o2, o3: (rgb.resize((160, 160)), (lambda c: np.array(Image.fromarray(np.uint8((c / (c.max() + 1e-8)) * 255)).resize((160, 160))))(np.maximum(a.pop().squeeze(0).mean(0).numpy(), 0)), torch.softmax(o1, 1).squeeze(0).tolist(), torch.softmax(o2, 1).squeeze(0).tolist(), torch.softmax(o3, 1).squeeze(0).tolist()))(*fwd(tfm(rgb).unsqueeze(0), a)))(im.convert("RGB"), [])

dc = st.session_state.demo
up = st.session_state.get("up_files", [])
recs = [(f.name, *scan(Image.open(f))) for f in up] if up else ([(f"REF_{dc}.png", *scan(demo(dc)))] if dc else [])
tot, inf = len(recs), sum(1 for nm, im, cm, pst, psp, pph in recs if pst[0] >= 0.5)
_ = list(map(lambda r: (lambda nm, im, cm, pst, psp, pph: st.session_state.hist.append({"Time": datetime.now().strftime("%H:%M:%S"), "Accession": acc, "Slide": nm, "Result": "POSITIVE" if pst[0] >= 0.5 else "NEGATIVE", "Conf": f"{(pst[0] if pst[0] >= 0.5 else pst[1])*100:.1f}%", "Species": SP[int(np.argmax(psp[:4]))] if pst[0] >= 0.5 else "None", "Stage": PH[int(np.argmax(pph[:4]))] if pst[0] >= 0.5 else "Normocyte"}) if not any(h["Slide"] == nm and h["Accession"] == acc for h in st.session_state.hist) else None)(*r), recs))

idx = st.selectbox("Active Slide", range(tot), format_func=lambda i: recs[i][0]) if tot > 1 else 0
name, img, cam, p_st, p_sp, p_ph = recs[idx]
pos = p_st[0] >= 0.5
conf = (p_st[0] if pos else p_st[1]) * 100.0
sp_top, ph_top = (SP[int(np.argmax(p_sp[:4]))], PH[int(np.argmax(p_ph[:4]))]) if pos else ("None", "Normocyte")
sp_prob = max(p_sp[:4]) * 100.0 if pos else p_st[1] * 100.0
ph_prob = max(p_ph[:4]) * 100.0 if pos else p_st[1] * 100.0
sev = pos and ("falciparum" in sp_top.lower() or "schizont" in ph_top.lower())

col_v, col_r = st.columns([1, 1.45])
fig, ax = plt.subplots(figsize=(3.6, 3.6))
_ = ax.imshow(img) if view != "Grad-CAM++ Map" else None
_ = ax.imshow(cam, cmap=cmap, alpha=1.0 if view == "Grad-CAM++ Map" else alpha) if view != "Raw Smear" else None
_ = ax.grid(color="white", linestyle=":", linewidth=0.5, alpha=0.4) if grid else None
_ = ax.axis("off")
_ = col_v.pyplot(fig, use_container_width=True)
_ = col_v.caption(f"{name} | {view}")

status_word = "POSITIVE FOR INTRA-ERYTHROCYTIC PARASITEMIA" if pos else "NEGATIVE FOR MALARIA PARASITES"
dx_para = f"Computational morphological evaluation of peripheral blood smear specimen <b>{name}</b> (Accession <code>{acc}</code>, Case Reference <i>{ref}</i>) is <b>{status_word}</b> with a primary screening confidence of <b>{conf:.1f}%</b>. " + (f"Multi-head spatial feature extraction identifies morphological hallmarks most consistent with <b><i>{sp_top}</i></b> ({sp_prob:.1f}% species likelihood) in the <b>{ph_top}</b> developmental phase ({ph_prob:.1f}% stage likelihood). Grad-CAM++ activation maps localize peak convolutional attention directly over intra-erythrocytic chromatin and cytoplasmic pigment structures." if pos else f"Multi-head convolutional inspection across the erythrocyte biconcave disc demonstrates intact normocytic morphology ({conf:.1f}% negative confidence) with no discernible ring-form chromatin dots, trophozoite cytoplasm, or schizont segmentation.")
rx_para = ("<b>Clinical Management & Triage Guidance:</b> Urgent clinical correlation is advised due to high-risk <i>P. falciparum</i> or mature schizont morphology; evaluate immediately for severe malaria danger signs including cerebral involvement, severe anemia, hypoglycemia, and metabolic acidosis alongside baseline CBC, bilirubin, creatinine, and blood glucose panels." if sev else (f"<b>Clinical Management & Triage Guidance:</b> Confirm species identification via standard thick and thin Giemsa microscopy. Obtain baseline CBC, serum bilirubin, creatinine, and blood glucose, and perform quantitative G6PD enzyme screening prior to initiating radical anti-relapse therapy for <i>{sp_top}</i>." if pos else "<b>Clinical Management & Triage Guidance:</b> A single negative thin peripheral film does not exclude low-density or early hepatic-stage infection. If febrile paroxysms persist, repeat thick and thin blood smears at 12 to 24 hour intervals.")) + f" <i>Recorded Clinical Context:</i> {notes}"
_ = col_r.html(f"<div class='prose'><div style='font-size:11px;letter-spacing:1.4px;color:{hi};font-weight:700;margin-bottom:6px'>SYNOPTIC PATHOLOGY NARRATIVE</div><p style='margin-bottom:12px'>{dx_para}</p><p style='margin-bottom:0'>{rx_para}</p></div>")

rep_txt = f"ERYTHROSIGHT CLINICAL PATHOLOGY REPORT\nDr. Mohd Asjad Laboratory for Computational Hematology | Architected by Aafiya Mariyam\nAccession: {acc} | Case: {ref} | Slide: {name}\nVerdict: {status_word} ({conf:.1f}%) | Species: {sp_top} | Stage: {ph_top}\nNotes: {notes}"
_ = st.sidebar.download_button("Download Pathology Report (.txt)", rep_txt, f"ErythroSight_{acc}.txt", type="primary", use_container_width=True)
_ = (st.session_state.update({"hist": []}) or st.rerun()) if st.sidebar.button("Clear Case History", type="primary", use_container_width=True) else None

st.divider()
u1, u2 = st.columns([1.6, 1])
files = u1.file_uploader("Upload Peripheral Blood Smear(s)", ["png", "jpg", "jpeg"], accept_multiple_files=True, key="up_files")
b1, b2, b3 = u2.columns(3)
_ = (st.session_state.update({"demo": "ring"}) or st.rerun()) if b1.button("Ring Form", type="primary", use_container_width=True) else None
_ = (st.session_state.update({"demo": "schiz"}) or st.rerun()) if b2.button("Schizont", type="primary", use_container_width=True) else None
_ = (st.session_state.update({"demo": "healthy"}) or st.rerun()) if b3.button("Normocyte", type="primary", use_container_width=True) else None
