"""
UHPC Beam Shear Strength — GP Probabilistic Predictor
Model : GP_ARD_RBF  |  n=532  |  26 features (20 raw + 6 engineered)
"""
import os, sys, threading
import numpy as np
from scipy.stats import norm
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

_BASE      = Path(__file__).resolve().parent
_MODEL_DIR = _BASE.parent / '模型代码'
sys.path.insert(0, str(_MODEL_DIR))
RESULT_DIR = str(_MODEL_DIR / 'results')

from vu_utils import load_full_model, gp_predict_raw, RAW_FEATURES, ALL_FEATURES  # noqa

import customtkinter as ctk
from tkinter import messagebox

# ── Constants ──────────────────────────────────────────────────────────────────
Z90 = 1.6449
Z95 = 1.9600

# Representative rectangular UHPC beam with steel fibres
EXAMPLE = {
    'h': 400.0, 'b': 200.0, 'bf1': 0.0, 'tf1': 0.0, 'bf2': 0.0, 'tf2': 0.0,
    'Ac': 80000.0,
    'rho_l': 0.02, 'fsy': 600.0,
    'sigma_p': 0.0, 'rho_p': 0.0,
    's': 0.0, 'rho_sv': 0.0, 'fsv': 0.0,
    'fc': 150.0, 'rho_f': 2.0, 'lf': 13.0, 'df': 0.20,
    'm': 2.5,
}

# Training-range limits for out-of-range warnings (approximate from dataset)
RANGES = {
    'h':      (50.0,   1800.0),
    'b':      (30.0,   2000.0),
    'bf1':    (0.0,    5000.0),
    'tf1':    (0.0,    500.0),
    'bf2':    (0.0,    5000.0),
    'tf2':    (0.0,    500.0),
    'Ac':     (1000.0, 6000000.0),
    'rho_l':  (0.0,    0.15),
    'fsy':    (100.0,  2000.0),
    'sigma_p':(0.0,    35.0),
    'rho_p':  (0.0,    0.12),
    's':      (0.0,    500.0),
    'rho_sv': (0.0,    0.06),
    'fsv':    (0.0,    2000.0),
    'fc':     (80.0,   260.0),
    'rho_f':  (0.0,    10.0),
    'lf':     (0.0,    25.0),
    'df':     (0.05,   0.50),
    'm':      (0.5,    8.0),
}

# ── Colour palette (steel-blue engineering theme) ──────────────────────────────
C = {
    'header':   '#1A3A5C',
    'sub_hdr':  '#90CAF9',
    'g_geom':   '#1565C0',
    'g_rebar':  '#1B5E20',
    'g_prestress':'#4A148C',
    'g_uhpc':   '#BF360C',
    'g_auto':   '#37474F',
    'pred':     '#1565C0',
    'unc':      '#283593',
    'rel':      '#B71C1C',
    'btn_p':    '#1A3A5C', 'btn_ph': '#0D2B45',
    'btn_e':    '#E65100', 'btn_eh': '#BF360C',
    'btn_c':    '#546E7A', 'btn_ch': '#37474F',
    'bg':       '#F4F6F8',
    'card':     '#FFFFFF',
    'border':   '#CFD8DC',
    'secondary':'#455A64',
    'unit':     '#607D8B',
    'auto_bg':  '#E3F2FD',
    'auto_lbl': '#1565C0',
    'annot':    '#78909C',
    'idle':     '#90A4AE',
    'pass':     '#2E7D32',
    'warn':     '#E65100',
    'fail':     '#C62828',
    'sb':       '#E0E8EF',
}

VU_THRESHOLDS = [100, 200, 300, 500, 750, 1000]   # kN


def _vu_grade(v: float) -> str:
    if v < 100:  return "Very Low  (< 100 kN)"
    if v < 300:  return "Low–Moderate  (100–300 kN)"
    if v < 600:  return "Moderate  (300–600 kN)"
    if v < 1200: return "High  (600–1200 kN)"
    return "Very High  (>= 1200 kN)"


def _beta_grade(b: float) -> tuple:
    if b >= 3.8:   return "Meets fib MC target  (beta >= 3.8)", C['pass']
    if b >= 1.645: return "Meets 95% serviceability",           C['warn']
    return "Below serviceability target",                        C['fail']


def _compute_derived(vals: dict) -> dict:
    """Compute lambda_f and all 6 engineered features from raw inputs."""
    rho_f  = vals.get('rho_f',  0.0)
    lf     = vals.get('lf',     0.0)
    df_val = vals.get('df',     1e-6)
    rho_sv = vals.get('rho_sv', 0.0)
    fsv    = vals.get('fsv',    0.0)
    rho_l  = vals.get('rho_l',  0.0)
    fsy    = vals.get('fsy',    0.0)
    rho_p  = vals.get('rho_p',  0.0)
    sig_p  = vals.get('sigma_p',0.0)
    m_val  = vals.get('m',      0.0)
    h_val  = vals.get('h',      1.0)
    Ac     = vals.get('Ac',     1.0)
    b_val  = max(vals.get('b',  1.0), 1.0)
    h_val  = max(h_val, 1.0)
    fc_val = vals.get('fc',     0.0)

    lambda_f    = (rho_f / 100.0) * lf / max(df_val, 1e-6)
    V_fiber     = lambda_f * fc_val
    V_stirrup   = rho_sv  * fsv
    V_long      = rho_l   * fsy
    V_prestress = rho_p   * sig_p
    Shear_depth = m_val   * h_val
    Section_eff = Ac      / (b_val * h_val)

    return dict(lambda_f=lambda_f, V_fiber=V_fiber, V_stirrup=V_stirrup,
                V_long=V_long, V_prestress=V_prestress,
                Shear_depth=Shear_depth, Section_eff=Section_eff)


# ── Main App ───────────────────────────────────────────────────────────────────
class App(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("UHPC Beam Shear Strength — GP Probabilistic Predictor")
        self.geometry("1480x920")
        self.minsize(1280, 820)
        self.configure(fg_color=C['bg'])
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self._model = self._lk = self._sc = None
        self._ready = False
        self._entries:   dict[str, ctk.CTkEntry] = {}
        self._auto_lbls: dict[str, ctk.CTkLabel] = {}

        self._build()
        threading.Thread(target=self._load_model_bg, daemon=True).start()

    # ── model load ────────────────────────────────────────────────────────────
    def _load_model_bg(self):
        self._set_status("Loading GP_ARD_RBF checkpoint...")
        try:
            m, lk, sc = load_full_model(RESULT_DIR)
            self._model, self._lk, self._sc = m, lk, sc
            self._ready = True
            self.after(0, lambda: self._set_status(
                "GP_ARD_RBF ready   "
                "R2 = 0.895 +- 0.055    "
                "PICP90 = 89.5%    PICP95 = 92.6%    ECE = 0.0878"))
        except Exception as ex:
            self.after(0, lambda: self._set_status(f"Load error: {ex}"))

    # ── layout ────────────────────────────────────────────────────────────────
    def _build(self):
        self.grid_rowconfigure(0, weight=0)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1)
        self.grid_rowconfigure(3, weight=0)
        self.grid_columnconfigure(0, weight=1)
        self._build_banner()
        self._build_input_card()
        self._build_output_row()
        self._build_statusbar()

    # ── banner ────────────────────────────────────────────────────────────────
    def _build_banner(self):
        bn = ctk.CTkFrame(self, fg_color=C['header'], corner_radius=0, height=86)
        bn.grid(row=0, column=0, sticky='ew')
        bn.grid_propagate(False)
        bn.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bn,
                     text="UHPC Beam Shear Strength — GP Probabilistic Predictor",
                     font=ctk.CTkFont("Arial", 22, "bold"),
                     text_color="#FFFFFF").grid(row=0, column=0, pady=(16, 3))
        ctk.CTkLabel(bn,
                     text=("GP_ARD_RBF  ·  n = 532  ·  26 Features (20 raw + 6 engineered)  ·  "
                           "Calibrated 90%/95% Prediction Intervals  ·  Reliability Index beta"),
                     font=ctk.CTkFont("Arial", 11),
                     text_color=C['sub_hdr']).grid(row=1, column=0, pady=(0, 14))

    # ── input card ────────────────────────────────────────────────────────────
    def _build_input_card(self):
        card = ctk.CTkFrame(self, fg_color=C['card'], corner_radius=12,
                            border_width=1, border_color=C['border'])
        card.grid(row=1, column=0, sticky='ew', padx=18, pady=(12, 0))
        for i in range(8):
            card.grid_columnconfigure(i, weight=(1 if i % 2 == 0 else 0))

        self._build_group_geometry(card,   col=0)
        self._divider(card, col=1)
        self._build_group_rebar(card,      col=2)
        self._divider(card, col=3)
        self._build_group_uhpc(card,       col=4)
        self._divider(card, col=5)
        self._build_group_auto(card,       col=6)

        btn_row = ctk.CTkFrame(card, fg_color='transparent')
        btn_row.grid(row=1, column=0, columnspan=7, pady=(2, 14))
        ctk.CTkButton(btn_row, text="PREDICT", width=145, height=46,
                      font=ctk.CTkFont("Arial", 14, "bold"),
                      fg_color=C['btn_p'], hover_color=C['btn_ph'],
                      corner_radius=8, command=self._predict).pack(side='left', padx=8)
        ctk.CTkButton(btn_row, text="EXAMPLE", width=118, height=46,
                      font=ctk.CTkFont("Arial", 13),
                      fg_color=C['btn_e'], hover_color=C['btn_eh'],
                      corner_radius=8, command=self._example).pack(side='left', padx=8)
        ctk.CTkButton(btn_row, text="CLEAR", width=108, height=46,
                      font=ctk.CTkFont("Arial", 13),
                      fg_color=C['btn_c'], hover_color=C['btn_ch'],
                      corner_radius=8, command=self._clear).pack(side='left', padx=8)
        ctk.CTkLabel(btn_row,
                     text="  * leave unused components at 0   |   lambda_f and engineered features auto-computed",
                     font=ctk.CTkFont("Arial", 11),
                     text_color=C['annot']).pack(side='left', padx=12)

    # ── group: GEOMETRY ───────────────────────────────────────────────────────
    def _build_group_geometry(self, parent, col):
        grp = self._grp_frame(parent, col)
        self._group_hdr(grp, "GEOMETRY", C['g_geom'])
        for r, (lbl, feat, unit) in enumerate([
            ("h  *",   'h',   "mm"),
            ("b  *",   'b',   "mm"),
            ("Ac *",   'Ac',  "mm2"),
            ("bf1",    'bf1', "mm"),
            ("tf1",    'tf1', "mm"),
            ("bf2",    'bf2', "mm"),
            ("tf2",    'tf2', "mm"),
        ], start=1):
            self._entry_row(grp, r, lbl, feat, unit)

    # ── group: REBAR, PRESTRESS & STIRRUPS ────────────────────────────────────
    def _build_group_rebar(self, parent, col):
        grp = self._grp_frame(parent, col)
        self._group_hdr(grp, "REINFORCEMENT", C['g_rebar'])
        for r, (lbl, feat, unit) in enumerate([
            ("rho_l",   'rho_l',   "—"),
            ("fsy",     'fsy',     "MPa"),
            ("rho_p",   'rho_p',   "—"),
            ("sigma_p", 'sigma_p', "MPa"),
            ("s",       's',       "mm"),
            ("rho_sv",  'rho_sv',  "—"),
            ("fsv",     'fsv',     "MPa"),
        ], start=1):
            self._entry_row(grp, r, lbl, feat, unit)

    # ── group: UHPC MATERIAL + LOADING ───────────────────────────────────────
    def _build_group_uhpc(self, parent, col):
        grp = self._grp_frame(parent, col)
        self._group_hdr(grp, "UHPC MATERIAL & LOADING", C['g_uhpc'])
        for r, (lbl, feat, unit) in enumerate([
            ("fc  *",  'fc',    "MPa"),
            ("rho_f",  'rho_f', "vol%"),
            ("lf",     'lf',    "mm"),
            ("df",     'df',    "mm"),
            ("m  *",   'm',     "—"),
        ], start=1):
            self._entry_row(grp, r, lbl, feat, unit)

    # ── group: AUTO-COMPUTED ─────────────────────────────────────────────────
    def _build_group_auto(self, parent, col):
        grp = self._grp_frame(parent, col)
        self._group_hdr(grp, "AUTO-COMPUTED", C['g_auto'])

        bg_frame = ctk.CTkFrame(grp, fg_color=C['auto_bg'], corner_radius=8)
        bg_frame.grid(row=1, column=0, columnspan=3, sticky='ew', padx=4, pady=(2, 6))
        bg_frame.grid_columnconfigure(0, weight=1)

        defs = [
            ("lambda_f",    "(rho_f/100) x lf/df", "—"),
            ("V_fiber",     "lambda_f x fc",         "kN-equiv"),
            ("V_stirrup",   "rho_sv x fsv",          "—"),
            ("V_long",      "rho_l x fsy",           "—"),
            ("V_prestress", "rho_p x sigma_p",       "—"),
            ("Shear_depth", "m x h",                 "mm"),
            ("Section_eff", "Ac / (b x h)",          "—"),
        ]
        for ri, (key, formula, unit) in enumerate(defs):
            ctk.CTkLabel(bg_frame, text=f"{key}",
                         font=ctk.CTkFont("Arial", 10, "bold"),
                         text_color=C['g_auto']).grid(
                row=ri*2, column=0, sticky='w', padx=10,
                pady=(6 if ri == 0 else 1, 0))
            ctk.CTkLabel(bg_frame, text=f"= {formula}",
                         font=ctk.CTkFont("Arial", 9),
                         text_color=C['annot']).grid(
                row=ri*2, column=0, sticky='e', padx=10,
                pady=(6 if ri == 0 else 1, 0))
            val_lbl = ctk.CTkLabel(bg_frame, text="—",
                                   font=ctk.CTkFont("Arial", 15, "bold"),
                                   text_color=C['auto_lbl'])
            val_lbl.grid(row=ri*2+1, column=0, pady=(0, 2))
            self._auto_lbls[key] = val_lbl

        ctk.CTkLabel(grp, text="Computed from raw inputs above",
                     font=ctk.CTkFont("Arial", 9),
                     text_color=C['annot']).grid(
            row=2, column=0, columnspan=3, pady=(4, 8))

    # ── output row ────────────────────────────────────────────────────────────
    def _build_output_row(self):
        row = ctk.CTkFrame(self, fg_color='transparent')
        row.grid(row=2, column=0, sticky='nsew', padx=18, pady=12)
        row.grid_columnconfigure(0, weight=5)
        row.grid_columnconfigure(1, weight=4)
        row.grid_columnconfigure(2, weight=6)
        row.grid_rowconfigure(0, weight=1)
        self._build_card_prediction(row, col=0)
        self._build_card_uncertainty(row, col=1)
        self._build_card_reliability(row, col=2)

    # ── card: PREDICTION ──────────────────────────────────────────────────────
    def _build_card_prediction(self, parent, col):
        card = self._output_card(parent, col, pad=(0, 8))
        self._card_hdr(card, "GP Prediction  —  Shear Strength", C['pred'])
        inner = ctk.CTkFrame(card, fg_color='transparent')
        inner.grid(row=1, column=0, sticky='nsew')
        inner.grid_columnconfigure(0, weight=1)

        self._lbl_mean = ctk.CTkLabel(inner, text="—  kN",
                                      font=ctk.CTkFont("Arial", 48, "bold"),
                                      text_color=C['pred'])
        self._lbl_mean.grid(row=0, column=0, pady=(16, 4))

        self._lbl_pi90 = ctk.CTkLabel(inner, text="90% PI:  —",
                                      font=ctk.CTkFont("Arial", 13),
                                      text_color=C['secondary'])
        self._lbl_pi90.grid(row=1, column=0, pady=2)

        self._lbl_pi95 = ctk.CTkLabel(inner, text="95% PI:  —",
                                      font=ctk.CTkFont("Arial", 13),
                                      text_color=C['secondary'])
        self._lbl_pi95.grid(row=2, column=0, pady=2)

        self._lbl_vu_grade = ctk.CTkLabel(inner, text="",
                                           font=ctk.CTkFont("Arial", 12, slant="italic"),
                                           text_color=C['idle'])
        self._lbl_vu_grade.grid(row=3, column=0, pady=(8, 4))

        badge = ctk.CTkFrame(inner, fg_color='#E3F2FD', corner_radius=8)
        badge.grid(row=4, column=0, padx=20, pady=(4, 16), sticky='ew')
        ctk.CTkLabel(badge,
                     text="R2=0.895    RMSE=119.6 kN    PICP95=92.6%",
                     font=ctk.CTkFont("Arial", 10),
                     text_color=C['auto_lbl']).pack(pady=6)

    # ── card: UNCERTAINTY ─────────────────────────────────────────────────────
    def _build_card_uncertainty(self, parent, col):
        card = self._output_card(parent, col, pad=(8, 8))
        self._card_hdr(card, "Uncertainty Decomposition", C['unc'])
        inner = ctk.CTkFrame(card, fg_color='transparent')
        inner.grid(row=1, column=0, sticky='nsew', padx=14)
        inner.grid_columnconfigure(0, weight=1)

        unc_defs = [
            ("sig_total",     "Total predictive std",    C['unc']),
            ("sig_epistemic", "Epistemic  (reducible)",  '#1565C0'),
            ("sig_aleatoric", "Aleatoric  (irreducible)", "#6A1B9A"),
        ]
        self._unc_vals: dict[str, ctk.CTkLabel] = {}
        for ri, (key, desc, col_v) in enumerate(unc_defs):
            ctk.CTkLabel(inner, text=desc + ":",
                         font=ctk.CTkFont("Arial", 12),
                         text_color=C['secondary'],
                         anchor='w').grid(row=ri*2, column=0,
                                          sticky='ew', pady=(16 if ri == 0 else 8, 0))
            lbl = ctk.CTkLabel(inner, text="—",
                               font=ctk.CTkFont("Arial", 22, "bold"),
                               text_color=col_v)
            lbl.grid(row=ri*2+1, column=0, pady=(0, 4))
            self._unc_vals[key] = lbl

        ctk.CTkLabel(inner,
                     text="sig_ale is near-constant (GP noise term)\n"
                          "sig_epi reflects data sparsity in the region",
                     font=ctk.CTkFont("Arial", 10),
                     text_color=C['annot'],
                     justify='center').grid(row=7, column=0, pady=(8, 16))

    # ── card: RELIABILITY ─────────────────────────────────────────────────────
    def _build_card_reliability(self, parent, col):
        card = self._output_card(parent, col, pad=(8, 0))
        self._card_hdr(card,
                       "Reliability Index  beta = Phi_inv(P(Vu >= v_target))",
                       C['rel'])
        inner = ctk.CTkFrame(card, fg_color='transparent')
        inner.grid(row=1, column=0, sticky='nsew', padx=14)
        for ci in range(4):
            inner.grid_columnconfigure(ci, weight=1)

        hdrs = ["v_target (kN)", "P(Vu >= v)", "beta", "Status"]
        for ci, txt in enumerate(hdrs):
            ctk.CTkLabel(inner, text=txt,
                         font=ctk.CTkFont("Arial", 11, "bold"),
                         text_color=C['rel']).grid(row=0, column=ci, pady=(14, 6))

        self._rel_rows: list = []
        for ri, vt in enumerate(VU_THRESHOLDS, start=1):
            lbl_vt = ctk.CTkLabel(inner, text=f"{vt}",
                                  font=ctk.CTkFont("Arial", 12),
                                  text_color=C['secondary'])
            lbl_vt.grid(row=ri, column=0, pady=4)
            lbl_p = ctk.CTkLabel(inner, text="—",
                                 font=ctk.CTkFont("Arial", 12),
                                 text_color=C['secondary'])
            lbl_p.grid(row=ri, column=1, pady=4)
            lbl_b = ctk.CTkLabel(inner, text="—",
                                 font=ctk.CTkFont("Arial", 12, "bold"),
                                 text_color=C['secondary'])
            lbl_b.grid(row=ri, column=2, pady=4)
            lbl_s = ctk.CTkLabel(inner, text="",
                                 font=ctk.CTkFont("Arial", 10),
                                 text_color=C['idle'])
            lbl_s.grid(row=ri, column=3, pady=4)
            self._rel_rows.append((vt, lbl_p, lbl_b, lbl_s))

        ctk.CTkFrame(inner, fg_color=C['border'], height=1).grid(
            row=len(VU_THRESHOLDS)+1, column=0, columnspan=4,
            sticky='ew', padx=4, pady=(6, 2))

        self._lbl_verdict = ctk.CTkLabel(inner, text="",
                                          font=ctk.CTkFont("Arial", 11, "bold"),
                                          text_color=C['idle'],
                                          wraplength=340)
        self._lbl_verdict.grid(row=len(VU_THRESHOLDS)+2, column=0,
                                columnspan=4, pady=(4, 16))

    # ── status bar ────────────────────────────────────────────────────────────
    def _build_statusbar(self):
        bar = ctk.CTkFrame(self, fg_color=C['sb'], corner_radius=0, height=28)
        bar.grid(row=3, column=0, sticky='ew')
        bar.grid_propagate(False)
        self._status_lbl = ctk.CTkLabel(bar, text="Initialising...",
                                         font=ctk.CTkFont("Arial", 11),
                                         text_color=C['secondary'])
        self._status_lbl.place(relx=0.01, rely=0.5, anchor='w')

    def _set_status(self, msg: str):
        if hasattr(self, '_status_lbl'):
            self._status_lbl.configure(text=msg)

    # ── predict ───────────────────────────────────────────────────────────────
    def _predict(self):
        if not self._ready:
            messagebox.showwarning("Not Ready", "GP model is still loading, please wait.")
            return
        try:
            vals = {}
            for feat in RAW_FEATURES:
                if feat == 'lambda_f':
                    continue   # auto-computed
                raw = self._entries[feat].get().strip()
                vals[feat] = float(raw) if raw else 0.0
        except ValueError:
            messagebox.showerror("Input Error",
                                 "All fields must be numeric (or empty for 0).")
            return

        warns = [f"  {f} = {vals[f]} outside [{lo}, {hi}]"
                 for f, (lo, hi) in RANGES.items()
                 if f in vals and not (lo <= vals[f] <= hi)]
        if warns:
            msg = "Inputs outside training range:\n\n" + "\n".join(warns)
            msg += "\n\nProceed with extrapolated prediction?"
            if not messagebox.askyesno("Out of Range", msg):
                return

        derived = _compute_derived(vals)
        vals['lambda_f'] = derived['lambda_f']

        x26 = np.array([[vals[f] for f in RAW_FEATURES] +
                         [derived['V_fiber'], derived['V_stirrup'],
                          derived['V_long'],   derived['V_prestress'],
                          derived['Shear_depth'], derived['Section_eff']]],
                        dtype=np.float64)

        mu, sig, epi, ale = gp_predict_raw(self._model, self._lk, x26, self._sc)
        mu_  = float(mu[0]);  sig_ = float(sig[0])
        epi_ = float(epi[0]); ale_ = float(ale[0])

        lo90, hi90 = mu_ - Z90*sig_, mu_ + Z90*sig_
        lo95, hi95 = mu_ - Z95*sig_, mu_ + Z95*sig_

        self._lbl_mean.configure(text=f"{mu_:.1f}  kN")
        self._lbl_pi90.configure(
            text=f"90% PI:  [{max(lo90,0):.1f},  {hi90:.1f}]  kN")
        self._lbl_pi95.configure(
            text=f"95% PI:  [{max(lo95,0):.1f},  {hi95:.1f}]  kN")
        self._lbl_vu_grade.configure(
            text=_vu_grade(mu_), text_color=C['secondary'])

        self._unc_vals['sig_total'].configure(text=f"{sig_:.2f} kN")
        self._unc_vals['sig_epistemic'].configure(text=f"{epi_:.2f} kN")
        self._unc_vals['sig_aleatoric'].configure(text=f"{ale_:.2f} kN")

        for key, val in derived.items():
            if key in self._auto_lbls:
                self._auto_lbls[key].configure(text=f"{val:.3g}")

        best_b200 = None
        for vt, lbl_p, lbl_b, lbl_s in self._rel_rows:
            z    = (vt - mu_) / max(sig_, 1e-9)
            p_ex = float(np.clip(norm.sf(z) * 100, 0.0, 100.0))
            beta = float(norm.ppf(np.clip(p_ex / 100, 1e-9, 1 - 1e-9)))
            lbl_p.configure(text=f"{p_ex:.1f}%")
            lbl_b.configure(text=f"{beta:.3f}")
            if beta >= 3.8:
                clr = C['pass']; status = "fib MC ok"
            elif beta >= 1.645:
                clr = C['warn']; status = "95% ok"
            else:
                clr = C['fail']; status = "below"
            lbl_b.configure(text_color=clr)
            lbl_p.configure(text_color=clr)
            lbl_s.configure(text=status, text_color=clr)
            if vt == 200:
                best_b200 = beta

        verdict_txt, verdict_col = _beta_grade(
            best_b200 if best_b200 is not None else -99)
        self._lbl_verdict.configure(
            text=f"At v_target = 200 kN:  {verdict_txt}",
            text_color=verdict_col)

        self._set_status(
            f"Predicted  —  "
            f"fc={vals['fc']:.0f} MPa   rho_f={vals['rho_f']:.1f}%   "
            f"Ac={vals['Ac']:.0f} mm2   m={vals['m']:.2f}   "
            f"Vu = {mu_:.1f} +- {sig_:.1f} kN   "
            f"(epi={epi_:.1f}  ale={ale_:.1f})")

    # ── example / clear ───────────────────────────────────────────────────────
    def _example(self):
        self._clear()
        for feat, val in EXAMPLE.items():
            if feat in self._entries:
                self._entries[feat].insert(0, str(val))
        derived = _compute_derived(EXAMPLE)
        for key, val in derived.items():
            if key in self._auto_lbls:
                self._auto_lbls[key].configure(text=f"{val:.3g}")
        self._set_status(
            "Example: Rectangular UHPC  h=400 b=200 fc=150 MPa rho_f=2%  "
            "lf=13 df=0.20  m=2.5  (plain, no stirrups/prestress)")

    def _clear(self):
        for e in self._entries.values():
            e.delete(0, 'end')
        for lbl in self._auto_lbls.values():
            lbl.configure(text="—")
        self._lbl_mean.configure(text="—  kN")
        self._lbl_pi90.configure(text="90% PI:  —")
        self._lbl_pi95.configure(text="95% PI:  —")
        self._lbl_vu_grade.configure(text="", text_color=C['idle'])
        for lbl in self._unc_vals.values():
            lbl.configure(text="—")
        for _, lp, lb, ls in self._rel_rows:
            lp.configure(text="—", text_color=C['secondary'])
            lb.configure(text="—", text_color=C['secondary'])
            ls.configure(text="", text_color=C['idle'])
        self._lbl_verdict.configure(text="", text_color=C['idle'])
        self._set_status("Cleared.")

    # ── layout helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _grp_frame(parent, col):
        grp = ctk.CTkFrame(parent, fg_color='transparent')
        grp.grid(row=0, column=col, sticky='nsew', padx=10, pady=10)
        grp.grid_columnconfigure(1, weight=1)
        return grp

    @staticmethod
    def _group_hdr(parent, text, color):
        hdr = ctk.CTkFrame(parent, fg_color=color, corner_radius=6, height=30)
        hdr.grid(row=0, column=0, columnspan=3, sticky='ew', pady=(0, 6))
        hdr.grid_propagate(False)
        ctk.CTkLabel(hdr, text=text,
                     font=ctk.CTkFont("Arial", 11, "bold"),
                     text_color="white").place(relx=0.5, rely=0.5, anchor='center')

    @staticmethod
    def _divider(parent, col):
        ctk.CTkFrame(parent, fg_color=C['border'], width=1).grid(
            row=0, column=col, sticky='ns', padx=2, pady=12)

    def _entry_row(self, grp, row, label, feat, unit):
        ctk.CTkLabel(grp, text=label,
                     font=ctk.CTkFont("Arial", 12, "bold"),
                     text_color=C['secondary']).grid(
            row=row, column=0, sticky='e', padx=(0, 6), pady=4)
        entry = ctk.CTkEntry(grp, width=88, height=32,
                             font=ctk.CTkFont("Arial", 12),
                             corner_radius=6, border_color=C['border'])
        entry.grid(row=row, column=1, padx=3, pady=4)
        ctk.CTkLabel(grp, text=unit,
                     font=ctk.CTkFont("Arial", 10),
                     text_color=C['unit']).grid(row=row, column=2,
                                                 sticky='w', padx=(3, 0))
        self._entries[feat] = entry

    @staticmethod
    def _output_card(parent, col, pad=(0, 0)):
        card = ctk.CTkFrame(parent, fg_color=C['card'], corner_radius=12,
                            border_width=1, border_color=C['border'])
        card.grid(row=0, column=col, sticky='nsew', padx=pad)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)
        return card

    @staticmethod
    def _card_hdr(card, text, color):
        hdr = ctk.CTkFrame(card, fg_color=color, corner_radius=8, height=42)
        hdr.grid(row=0, column=0, sticky='ew', padx=10, pady=(10, 6))
        hdr.grid_propagate(False)
        ctk.CTkLabel(hdr, text=text,
                     font=ctk.CTkFont("Arial", 13, "bold"),
                     text_color="white").place(relx=0.5, rely=0.5, anchor='center')
        return hdr


if __name__ == '__main__':
    app = App()
    app.mainloop()
