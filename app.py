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
