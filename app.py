import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

st.set_page_config(page_title="ErythroSight | Clinical Hematology", layout="wide")
st.session_state.setdefault("history", [])
st.session_state.setdefault("demo", "ring")

dark = st.sidebar.radio("Console Luminance", ["Dark PACS", "Clinical Light"]) == "Dark PACS"
view = st.sidebar.radio("Optics Mode", ["Blended Overlay", "Raw Smear", "Grad-CAM++ Map"])
alpha = st.sidebar.slider("Heatmap Alpha", 0.0, 1.0, 0.45, 0.05)
cmap = st.sidebar.selectbox("Spectrum", ["inferno", "jet", "plasma", "viridis"])
grid = st.sidebar.toggle("Ocular Reticle", True)
acc_id = st.sidebar.text_input("Accession ID", "AIIMS-HEM-2026-104")
subj = st.sidebar.text_input("Subject", "29Y / Female")
notes = st.sidebar.text_area("Clinical Notes", "Acute tertian febrile paroxysms, peripheral thin smear.", height=65)

bg, card, fg, bdr = ("#090D16", "#111827", "#F8FAFC", "#1E293B") if dark else ("#F5F7FA", "#FFFFFF", "#0F172A", "#CBD5E1")
svg = '<svg width="42" height="42" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="29" stroke="#38BDF8" stroke-width="1.5" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="#E11D48" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.4"/><circle cx="40" cy="24" r="3" fill="#38BDF8"/></svg>'
st.html(f"<style>#MainMenu,footer,header{{visibility:hidden}}.stApp{{background:{bg};color:{fg}}}.es-hd{{display:flex;justify-content:space-between;align-items:center;background:{card};border:1px solid {bdr};border-left:4px solid #E11D48;padding:14px 20px;border-radius:8px;margin-bottom:12px}}.es-wm{{font-size:26px;font-weight:800}}.es-wm span{{color:#38BDF8}}</style><div class='es-hd'><div style='display:flex;gap:14px;align-items:center'>{svg}<div><div class='es-wm'>Erythro<span>Sight</span></div><div style='font-size:11px;letter-spacing:1.4px;opacity:0.75'>COMPUTATIONAL HEMATOLOGY &amp; SLIDE DIAGNOSTICS</div></div></div><div style='text-align:right;font-size:12px'><b>Dr. Mohd Asjad Laboratory for Computational Hematology</b><br>Architected by <b>Aafiya Mariyam</b> | <code>{acc_id}</code> ({subj})</div></div>")

URL = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
PATH = "erythrosight_v2_multinet.pth"
SP = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Uninfected"]
PH = ["Ring Stage", "Trophozoite", "Schizont", "Gametocyte", "Normal Normocyte"]

dl = lambda: open(PATH, "wb").write(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})).read()) if (not os.path.exists(PATH) or not (os.path.getsize(PATH) > 50000000)) else None

list(map(lambda r: st.session_state.history.append({"Time": datetime.now().strftime("%H:%M:%S"), "Accession": acc_id, "Slide": r, "Result": "POSITIVE" if r >= 0.5 else "NEGATIVE", "Conf": f"{(r if r >= 0.5 else r)*100:.1f}%", "Species": SP[int(np.argmax(r[:4]))] if r >= 0.5 else "None", "Stage": PH[int(np.argmax(r[:4]))] if r >= 0.5 else "Normocyte"}) if not any(h["Slide"] == r and h["Accession"] == acc_id for h in st.session_state.history) else None, recs))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cells", tot)
k2.metric("Infected", inf)
k3.metric("Parasitemia", f"{(inf/tot*100 if tot else 0):.1f}%")
k4.metric("Triage", "STAT" if inf else "ROUTINE")

idx = st.selectbox("Active Slide", range(tot), format_func=lambda i: recs[i]) if tot > 1 else 0
name, img, cam, p_st, p_sp, p_ph = recs[idx]
pos = p_st >= 0.5
sp_top = SP[int(np.argmax(p_sp[:4]))] if pos else "None"
ph_top = PH[int(np.argmax(p_ph[:4]))] if pos else "Normocyte"

left, right = st.columns([1, 1.4])
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(img) if view != "Grad-CAM++ Map" else None
ax.imshow(cam, cmap=cmap, alpha=1.0 if view == "Grad-CAM++ Map" else alpha) if view != "Raw Smear" else None
ax.grid(color="white", linestyle=":", linewidth=0.5, alpha=0.4) if grid else None
ax.axis("off")
left.pyplot(fig, use_container_width=True)
left.caption(f"{name} | {view}")

t1, t2, t3, t4 = right.tabs(["Summary", "Species & Stage", "WHO Protocol", "History & Export"])
t1.error(f"POSITIVE ({p_st*100:.1f}%)") if pos else t1.success(f"NEGATIVE ({p_st*100:.1f}%)")
t1.metric("Species", sp_top)
t1.metric("Life Stage", ph_top)
t1.info(f"Notes: {notes}")

list(map(lambda i: t2.progress(float(min(max(p_sp[i], 0.0), 1.0)), text=f"{SP[i]}: {p_sp[i]*100:.1f}%"), range(4))) if pos else t2.info("Uninfected RBC")
t2.divider()
list(map(lambda i: t2.progress(float(min(max(p_ph[i], 0.0), 1.0)), text=f"{PH[i]}: {p_ph[i]*100:.1f}%"), range(4))) if pos else t2.info("Normal morphology")

sev = pos and ("falciparum" in sp_top.lower() or "schizont" in ph_top.lower())
t3.error("HIGH RISK: P. falciparum / Schizont detected. Screen urgently for severe malaria criteria.") if sev else (t3.warning(f"CONFIRMED ({sp_top}): Verify on thick/thin smear & run G6PD test before radical therapy.") if pos else t3.success("NEGATIVE: Repeat smear in 12–24h if fever persists."))

t4.dataframe(st.session_state.history, use_container_width=True, height=170)
rep = "\n".join([f"ERYTHROSIGHT REPORT | Dr. Mohd Asjad Laboratory for Computational Hematology | Aafiya Mariyam", f"Accession: {acc_id} | Subject: {subj} | Notes: {notes}"] + [f"{h['Time']} | {h['Slide']} | {h['Result']} ({h['Conf']}) | {h['Species']} | {h['Stage']}" for h in st.session_state.history])
t4.download_button("Export Report (.txt)", rep, f"ErythroSight_{acc_id}.txt", use_container_width=True)
st.session_state.update({"history": []}) or st.rerun() if t4.button("Clear Log", use_container_width=True) else None
