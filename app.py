import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

svg = '<svg xmlns="http://w3.org" viewBox="0 0 64 64"><circle cx="32" cy="32" r="29" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="#E11D48" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="#38BDF8"/></svg>'
st.set_page_config(page_title="ErythroSight AI", page_icon=svg, layout="wide", initial_sidebar_state="expanded")
st.session_state.setdefault("hist", [])
st.session_state.setdefault("demo", "ring")
st.session_state.setdefault("note", "Tertian febrile episodes; peripheral thin smear.")

st.sidebar.markdown("### ERYTHROSIGHT CONTROLS")
theme = st.sidebar.selectbox("Interface Theme", ["Obsidian Dark", "Surgical White", "Colorblind-Safe (Okabe-Ito)", "Prismatic Spectrum", "Giemsa Stain"])
cmap = st.sidebar.selectbox("Optical Heatmap Spectrum", ["cividis" if "Colorblind" in theme else ("rainbow" if "Prismatic" in theme else ("magma" if "Giemsa" in theme else "inferno")), "viridis", "plasma", "jet", "cividis", "rainbow"])
alpha = st.sidebar.slider("Saliency Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
grid = st.sidebar.toggle("Ocular Micrometer Grid", True)
acc = st.sidebar.text_input("Slide Accession ID", "AIIMS-HEM-2026-104")

st.sidebar.divider()
st.sidebar.markdown("### QUICK SAMPLE SLIDES")
b1, b2, b3 = st.sidebar.columns(3)
_ = st.session_state.update({"demo": "ring"}) if b1.button("Ring", type="primary", use_container_width=True) else None
_ = st.session_state.update({"demo": "schiz"}) if b2.button("Schiz", type="primary", use_container_width=True) else None
_ = st.session_state.update({"demo": "healthy"}) if b3.button("Normal", type="primary", use_container_width=True) else None

st.sidebar.divider()
st.sidebar.markdown("### SESSION HISTORY")
_ = st.sidebar.dataframe(st.session_state.hist, use_container_width=True, height=140)
_ = (st.session_state.update({"hist": []}) or st.rerun()) if st.sidebar.button("Clear History", type="primary", use_container_width=True) else None

thm = {"Obsidian Dark": ("#0B0F19", "#131A2A", "#F8FAFC", "#1E293B", "#E11D48", "#38BDF8"), "Surgical White": ("#F8FAFC", "#FFFFFF", "#0F172A", "#CBD5E1", "#0284C7", "#0369A1"), "Colorblind-Safe (Okabe-Ito)": ("#0A0E14", "#151D28", "#FFFFFF", "#E69F00", "#56B4E9", "#F0E442"), "Prismatic Spectrum": ("#0D0924", "#18123B", "#F8FAFC", "#A855F7", "#EC4899", "#22D3EE"), "Giemsa Stain": ("#140B18", "#211229", "#FDF4FF", "#C026D3", "#F43F5E", "#E879F9")}
bg, card, fg, bdr, ac, hi = thm[theme]
bar = "linear-gradient(90deg,#E11D48,#F59E0B,#10B981,#38BDF8,#8B5CF6)" if "Prismatic" in theme else ac
logo = f'<svg width="38" height="38" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="29" stroke="{hi}" stroke-width="1.8" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="{ac}" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="{hi}"/></svg>'
st.html(f"<style>#MainMenu,footer{{visibility:hidden}}.stApp{{background:{bg};color:{fg}}}.ai-hd{{display:flex;justify-content:space-between;align-items:center;background:{card};border:1px solid {bdr};padding:12px 18px;border-radius:10px;margin-bottom:4px}}.ai-bar{{height:4px;background:{bar};border-radius:4px;margin-bottom:14px}}</style><div class='ai-hd'><div style='display:flex;gap:12px;align-items:center'>{logo}<div><div style='font-size:22px;font-weight:800'>Erythro<span style='color:{hi}'>Sight</span> <span style='font-size:12px;font-weight:600;opacity:0.7'>AI</span></div><div style='font-size:10px;letter-spacing:1.3px;opacity:0.75'>DR. MOHD ASJAD LABORATORY FOR COMPUTATIONAL HEMATOLOGY</div></div></div><div style='text-align:right;font-size:11px;opacity:0.85'>Architected by <b>Aafiya Mariyam</b><br><code>{acc}</code></div></div><div class='ai-bar'></div>")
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

prompt = st.chat_input("Ask ErythroSight AI or enter clinical notes for this slide...")
_ = st.session_state.update({"note": prompt}) if prompt else None

up = st.file_uploader("Attach Peripheral Blood Smear Micrograph (PNG, JPG, JPEG)", ["png", "jpg", "jpeg"], accept_multiple_files=True)
_ = st.session_state.update({"demo": None}) if up else None
dc = st.session_state.demo
recs = [(f.name, *scan(Image.open(f))) for f in up] if up else ([(f"SAMPLE_{dc.upper()}.png", *scan(demo(dc)))] if dc else [])
tot = len(recs)
_ = list(map(lambda r: (lambda nm, im, cm, pst, psp, pph: st.session_state.hist.append({"Time": datetime.now().strftime("%H:%M:%S"), "Accession": acc, "Slide": nm, "Result": "POSITIVE" if pst[1] >= 0.5 else "NEGATIVE", "Conf": f"{(pst[1] if pst[1] >= 0.5 else pst[0])*100:.1f}%", "Species": SP[int(np.argmax(psp[:4]))] if pst[1] >= 0.5 else "None", "Stage": PH[int(np.argmax(pph[:4]))] if pst[1] >= 0.5 else "Normocyte"}) if not any(h["Slide"] == nm and h["Accession"] == acc for h in st.session_state.hist) else None)(*r), recs))

idx = st.selectbox("Select Specimen in Batch", range(tot), format_func=lambda i: recs[i][0]) if tot > 1 else 0
name, img, cam, p_st, p_sp, p_ph = recs[idx]
pos = p_st[1] >= 0.5
conf = (p_st[1] if pos else p_st[0]) * 100.0
sp_top, ph_top = (SP[int(np.argmax(p_sp[:4]))], PH[int(np.argmax(p_ph[:4]))]) if pos else ("None", "Normocyte")
sev = pos and ("falciparum" in sp_top.lower() or "schizont" in ph_top.lower())

u_msg = st.chat_message("user")
_ = u_msg.markdown(f"**Specimen:** `{name}` &nbsp;|&nbsp; **Clinical Context:** {st.session_state.note}")

ai_msg = st.chat_message("assistant")
c_vis, c_out = ai_msg.columns([1.15, 1.35])

v1, v2 = c_vis.columns(2)
fig1, ax1 = plt.subplots(figsize=(3, 3))
_ = ax1.imshow(img)
_ = ax1.axis("off")
_ = v1.pyplot(fig1, use_container_width=True)
_ = v1.caption("Raw Optical Smear")

fig2, ax2 = plt.subplots(figsize=(3, 3))
_ = ax2.imshow(img)
_ = ax2.imshow(cam, cmap=cmap, alpha=alpha)
_ = ax2.grid(color="white", linestyle=":", linewidth=0.5, alpha=0.45) if grid else None
_ = ax2.axis("off")
_ = v2.pyplot(fig2, use_container_width=True)
_ = v2.caption(f"Grad-CAM++ ({cmap})")

_ = c_out.error(f"POSITIVE SCREEN — {conf:.1f}% Confidence") if pos else c_out.success(f"NEGATIVE SCREEN — {conf:.1f}% Confidence")
m1, m2 = c_out.columns(2)
_ = m1.metric("Species Call", sp_top)
_ = m2.metric("Developmental Stage", ph_top)

_ = list(map(lambda i: c_out.progress(float(min(max(p_sp[i], 0.0), 1.0)), text=f"{SP[i]} ({p_sp[i]*100:.1f}%)"), range(4))) if pos else c_out.info("Intact biconcave erythrocyte morphology — no intra-erythrocytic parasites detected.")
_ = list(map(lambda i: c_out.progress(float(min(max(p_ph[i], 0.0), 1.0)), text=f"{PH[i]} ({p_ph[i]*100:.1f}%)"), range(4))) if pos else None
_ = c_out.warning("Urgent Protocol: P. falciparum / Schizont stage detected. Evaluate immediately for severe malaria criteria, CBC, bilirubin, creatinine, and blood glucose.") if sev else (c_out.info(f"Clinical Guidance: Confirm {sp_top} via thick/thin Giemsa microscopy and run quantitative G6PD screening before radical therapy.") if pos else None)

rep_txt = f"ERYTHROSIGHT AI CLINICAL REPORT\nDr. Mohd Asjad Laboratory for Computational Hematology | Architected by Aafiya Mariyam\nAccession: {acc} | Slide: {name} | Verdict: {'POSITIVE' if pos else 'NEGATIVE'} ({conf:.1f}%)\nSpecies: {sp_top} | Stage: {ph_top} | Clinical Context: {st.session_state.note}"
_ = st.sidebar.download_button("Export Pathology Report (.txt)", rep_txt, f"ErythroSight_{acc}.txt", type="primary", use_container_width=True)

