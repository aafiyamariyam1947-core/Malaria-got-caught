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
