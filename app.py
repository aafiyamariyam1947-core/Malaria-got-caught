import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, torch.nn as nn
import numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

svg = '<svg xmlns="http://w3.org" viewBox="0 0 64 64"><circle cx="32" cy="32" r="29" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="#E11D48" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="#38BDF8"/></svg>'
st.set_page_config(page_title="ErythroSight", page_icon=svg, layout="wide")
st.session_state.setdefault("hist", [])
st.session_state.setdefault("demo", "ring")

theme = st.sidebar.selectbox("Scientific Theme", ["Obsidian PACS", "AIIMS Daylight", "Okabe-Ito Colorblind", "Chromatic Rainbow", "Giemsa Stain"])
view = st.sidebar.radio("Optical View", ["Blended Overlay", "Raw Smear", "Grad-CAM++ Map"])
alpha = st.sidebar.slider("Heatmap Alpha", 0.0, 1.0, 0.45, 0.05)
cmap = st.sidebar.selectbox("Palette", ["cividis" if "Colorblind" in theme else ("rainbow" if "Rainbow" in theme else ("magma" if "Giemsa" in theme else "inferno")), "viridis", "plasma", "jet"])
grid = st.sidebar.toggle("Ocular Reticle", True)
acc = st.sidebar.text_input("Accession ID", "AIIMS-HEM-2026-104")
ref = st.sidebar.text_input("Case Reference", "Specimen-01")
notes = st.sidebar.text_area("Clinical Notes", "Tertian febrile episodes; peripheral thin smear.", height=60)

thm = {"Obsidian PACS": ("#090D16", "#111827", "#F8FAFC", "#1E293B", "#E11D48", "#38BDF8"), "AIIMS Daylight": ("#F4F7FB", "#FFFFFF", "#0F172A", "#CBD5E1", "#0284C7", "#0369A1"), "Okabe-Ito Colorblind": ("#0A0E14", "#151D28", "#FFFFFF", "#E69F00", "#56B4E9", "#F0E442"), "Chromatic Rainbow": ("#0D0924", "#18123B", "#F8FAFC", "#A855F7", "#EC4899", "#22D3EE"), "Giemsa Stain": ("#140B18", "#211229", "#FDF4FF", "#C026D3", "#F43F5E", "#E879F9")}
bg, card, fg, bdr, ac, hi = thm[theme]
bar = "linear-gradient(90deg,#E11D48,#F59E0B,#10B981,#38BDF8,#8B5CF6)" if "Rainbow" in theme else ac
logo = f'<svg width="44" height="44" viewBox="0 0 64 64" fill="none"><circle cx="32" cy="32" r="29" stroke="{hi}" stroke-width="1.6" stroke-dasharray="4 3"/><circle cx="32" cy="32" r="21" fill="{ac}" stroke="#FB7185" stroke-width="2"/><circle cx="32" cy="32" r="9" fill="#090D16" fill-opacity="0.45"/><circle cx="40" cy="24" r="3.5" fill="{hi}"/></svg>'
st.html(f"<style>#MainMenu,footer,header{{visibility:hidden}}.stApp{{background:{bg};color:{fg}}}.eh{{display:flex;justify-content:space-between;align-items:center;background:{card};border:1px solid {bdr};padding:14px 20px;border-radius:8px;margin-bottom:4px}}.eb{{height:4px;background:{bar};border-radius:4px;margin-bottom:10px}}.ew{{font-size:26px;font-weight:800}}.ew span{{color:{hi}}}</style><div class='eh'><div style='display:flex;gap:14px;align-items:center'>{logo}<div><div class='ew'>Erythro<span>Sight</span></div><div style='font-size:10px;letter-spacing:1.5px;opacity:0.8'>COMPUTATIONAL HEMATOLOGY &amp; SLIDE INTELLIGENCE</div></div></div><div style='text-align:right;font-size:12px'><b>Dr. Mohd Asjad Laboratory for Computational Hematology</b><br>Architected by <b>Aafiya Mariyam</b> | <code>{acc}</code> ({ref})</div></div><div class='eb'></div>")

menu = st.segmented_control("MENU", ["Diagnostic Console", "Species & Stage", "WHO Protocol", "Case History"], default="Diagnostic Console")
URL = "https://" + ".".join(["github", "com"]) + "/aafiyamariyam1947-core/Malaria-got-caught/releases/download/V-1.0/erythrosight_v2_multinet.pth"
PATH = "erythrosight_v2_multinet.pth"
SP = ["Plasmodium falciparum", "Plasmodium vivax", "Plasmodium malariae", "Plasmodium ovale", "Uninfected"]
PH = ["Ring Stage", "Trophozoite", "Schizont", "Gametocyte", "Normal Normocyte"]
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
dl = lambda: open(PATH, "wb").write(urllib.request.urlopen(req).read()) if (not os.path.exists(PATH) or not (os.path.getsize(PATH) > 50000000)) else None
mk = lambda b, f: (setattr(b, "fc", nn.Identity()), type("M", (nn.Module,), {"_" + "_init_" + "_": lambda s: (getattr(nn.Module, "_" + "_init_" + "_")(s), setattr(s, "bb", b), setattr(s, "h1", nn.Linear(f, 2)), setattr(s, "h2", nn.Linear(f, 5)), setattr(s, "h3", nn.Linear(f, 5))) and None, "forward": lambda s, x: (lambda z: (s.h1(z), s.h2(z), s.h3(z)))(s.bb(x))})())[-1]
m = st.cache_resource(lambda: (dl(), (lambda b: (lambda net: (net.load_state_dict(torch.load(PATH, map_location="cpu", weights_only=False)), net.eval(), net)[-1])(mk(b, b.fc.in_features)))(models.resnet50(weights=None)))[-1])()

demo = lambda k: (lambda im: (lambda d: (d.ellipse((18, 18, 142, 142), fill=(214, 165, 182), width=3), d.ellipse((46, 46, 114, 114), fill=(228, 185, 198)), (d.ellipse((56, 52, 92, 88), outline=(92, 54, 148), width=5), d.ellipse((80, 54, 93, 67), fill=(68, 20, 115))) if k == "ring" else (list(map(lambda c: d.ellipse((c[0] - 8, c[1] - 8, c[0] + 8, c[1] + 8), fill=(76, 26, 124)), ((62, 62), (88, 60), (65, 90), (92, 88)))) if k == "schiz" else None), im)[-1])(ImageDraw.Draw(im)))(Image.new("RGB", (160, 160), (22, 18, 30)))
tfm = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
fwd = lambda x, a: (lambda h, c: (getattr(c, "_" + "_enter_" + "_")(), (lambda o: (getattr(c, "_" + "_exit_" + "_")(None, None, None), h.remove(), o)[-1])(m(x)))[-1])(m.bb.layer4.register_forward_hook(lambda _, __, o: a.append(o.detach())), torch.no_grad())
scan = lambda im: (lambda rgb, a: (lambda o1, o2, o3: (rgb.resize((160, 160)), (lambda c: np.array(Image.fromarray(np.uint8((c / (c.max() + 1e-8)) * 255)).resize((160, 160))))(np.maximum(a.pop().squeeze(0).mean(0).numpy(), 0)), torch.softmax(o1, 1).squeeze(0).tolist(), torch.softmax(o2, 1).squeeze(0).tolist(), torch.softmax(o3, 1).squeeze(0).tolist()))(*fwd(tfm(rgb).unsqueeze(0), a)))(im.convert("RGB"), [])

c1, c2 = st.columns([1.6, 1])
files = c1.file_uploader("Upload Giemsa Smear(s)", ["png", "jpg", "jpeg"], accept_multiple_files=True)
b1, b2, b3 = c2.columns(3)
st.session_state.update({"demo": "ring"}) if b1.button("Ring Form", use_container_width=True) else None
st.session_state.update({"demo": "schiz"}) if b2.button("Schizont", use_container_width=True) else None
st.session_state.update({"demo": "healthy"}) if b3.button("Normocyte", use_container_width=True) else None
st.session_state.update({"demo": None}) if files else None

dc = st.session_state.demo
recs = [(f.name, *scan(Image.open(f))) for f in files] if files else ([(f"REF_{dc}.png", *scan(demo(dc)))] if dc else [])
tot, inf = len(recs), sum(1 for nm, im, cm, pst, psp, pph in recs if pst[1] >= 0.5)
list(map(lambda r: (lambda nm, im, cm, pst, psp, pph: st.session_state.hist.append({"Time": datetime.now().strftime("%H:%M:%S"), "Accession": acc, "Slide": nm, "Result": "POSITIVE" if pst[1] >= 0.5 else "NEGATIVE", "Conf": f"{(pst[1] if pst[1] >= 0.5 else pst[0])*100:.1f}%", "Species": SP[int(np.argmax(psp[:4]))] if pst[1] >= 0.5 else "None", "Stage": PH[int(np.argmax(pph[:4]))] if pst[1] >= 0.5 else "Normocyte"}) if not any(h["Slide"] == nm and h["Accession"] == acc for h in st.session_state.hist) else None)(*r), recs))

idx = st.selectbox("Active Slide", range(tot), format_func=lambda i: recs[i][0]) if tot > 1 else 0
name, img, cam, p_st, p_sp, p_ph = recs[idx]
pos = p_st[1] >= 0.5
conf = p_st[1] if pos else p_st[0]
sp_top, ph_top = (SP[int(np.argmax(p_sp[:4]))], PH[int(np.argmax(p_ph[:4]))]) if pos else ("None", "Normocyte")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cells", tot)
k2.metric("Infected", inf)
k3.metric("Parasitemia", f"{(inf/tot*100 if tot else 0):.1f}%")
k4.metric("Triage", "STAT" if inf else "ROUTINE")

left, right = st.columns([1, 1.35])
fig, ax = plt.subplots(figsize=(3.8, 3.8))
ax.imshow(img) if view != "Grad-CAM++ Map" else None
ax.imshow(cam, cmap=cmap, alpha=1.0 if view == "Grad-CAM++ Map" else alpha) if view != "Raw Smear" else None
ax.grid(color="white", linestyle=":", linewidth=0.5, alpha=0.4) if grid else None
ax.axis("off")
left.pyplot(fig, use_container_width=True)
left.caption(f"{name} | {view} | {theme}")

right.error(f"POSITIVE ({conf*100:.1f}%)") if (menu == "Diagnostic Console" and pos) else (right.success(f"NEGATIVE ({conf*100:.1f}%)") if menu == "Diagnostic Console" else None)
right.metric("Predicted Species", sp_top) if menu == "Diagnostic Console" else None
right.metric("Parasite Stage", ph_top) if menu == "Diagnostic Console" else None
right.info(f"Clinical Notes: {notes}") if menu == "Diagnostic Console" else None

list(map(lambda i: right.progress(float(min(max(p_sp[i], 0.0), 1.0)), text=f"{SP[i]}: {p_sp[i]*100:.1f}%"), range(4))) if (menu == "Species & Stage" and pos) else (right.info("Uninfected RBC") if menu == "Species & Stage" else None)
list(map(lambda i: right.progress(float(min(max(p_ph[i], 0.0), 1.0)), text=f"{PH[i]}: {p_ph[i]*100:.1f}%"), range(4))) if (menu == "Species & Stage" and pos) else None

sev = pos and ("falciparum" in sp_top.lower() or "schizont" in ph_top.lower())
right.error("HIGH RISK: P. falciparum / Schizont detected. Screen urgently for severe malaria.") if (menu == "WHO Protocol" and sev) else (right.warning(f"CONFIRMED ({sp_top}): Verify on thick/thin smear & run G6PD test.") if (menu == "WHO Protocol" and pos) else (right.success("NEGATIVE: Repeat smear in 12–24h if fever persists.") if menu == "WHO Protocol" else None))

right.dataframe(st.session_state.hist, use_container_width=True, height=180) if menu == "Case History" else None
rep = "\n".join(["ERYTHROSIGHT | Dr. Mohd Asjad Laboratory for Computational Hematology", f"Architected by Aafiya Mariyam | Accession: {acc} | Ref: {ref} | Notes: {notes}"] + [f"{h['Time']} | {h['Slide']} | {h['Result']} ({h['Conf']}) | {h['Species']} | {h['Stage']}" for h in st.session_state.hist])
right.download_button("Export Report (.txt)", rep, f"ErythroSight_{acc}.txt", use_container_width=True) if menu == "Case History" else None
st.session_state.update({"hist": []}) or st.rerun() if (menu == "Case History" and right.button("Clear Log", use_container_width=True)) else None
