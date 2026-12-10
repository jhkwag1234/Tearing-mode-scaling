"""발표자료의 결과 그림 (6~11페이지).
입력: scan_map.json (scan_map.py의 결과), KDEMO 계산값(아래 표)
출력: fig_r_base.png   ka = 0.5에서 S에 따른 성장률 (기준 확인)
      fig_r_ka.png     파수에 따른 성장률 (S = 1e6 하나, 가장 빨리 자라는 모드 표시)
      fig_r_S.png      S에 따른 성장률: 세 가지 경우 (13번 슬라이드의 중심 그림)
      fig_r_map.png    지수의 지도 (ka-S 평면)
      fig_r_kg.png     KDEMO: 저항에 따른 성장률
      fig_r_kd.png     KDEMO: 저항에 따른 층의 폭
      fig_r_extrap.png 실제 저항까지 외삽한 층의 폭
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from tearing1d import C_FKR

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Malgun Gothic", "Noto Sans CJK KR", "sans-serif"], "mathtext.fontset": "cm", "font.size": 14,
    "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8, "axes.labelcolor": "#191919",
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.7, "savefig.dpi": 300,
})
BLUE, NAVY, ORANGE, AQUA, INK, MUTED, GREY = "#257de0", "#0e3d7e", "#f47230", "#00b894", "#191919", "#666666", "#9a9a9a"
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), transparent=True); plt.close(fig)

d = json.load(open("scan_map.json"))
S = np.array(d["S"]); k = np.array(d["kappa"]); G = np.array(d["gamma"])
P = -np.gradient(np.log(G), np.log(S), axis=0)             # 국소 지수 p = dln(gamma)/dln(eta)
SL = np.array(d["S_line"]); g5 = np.array(d["g_k05"]); g2 = np.array(d["g_k002"])
SS = np.array(d["S_max"]); gm = np.array(d["g_max"]); kk = np.array(d["k_max"])

# ---------------- 1. 기준 확인: ka = 0.5 ----------------
fkr5 = C_FKR*SL**-0.6*0.5**0.4*3.0**0.8                    # ka = 0.5이면 Delta' a = 3
slope = np.polyfit(np.log(SL[SL >= 1e6]), np.log(g5[SL >= 1e6]), 1)[0]
print("ka=0.5: slope %.4f, ratio at 1e3 %.3f, at 1e8 %.3f" % (slope, g5[0]/fkr5[0], g5[-1]/fkr5[-1]))
fig, ax = plt.subplots(figsize=(6.6, 4.5))
ax.plot(SL, fkr5, color=GREY, lw=2.0)
ax.plot(SL[::2], g5[::2], "o", color=BLUE, ms=8.5, mec="white", mew=1.3, zorder=5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(6e2, 1.7e8); ax.set_ylim(8e-6, 3e-2)
ax.set_xlabel(r"$S$   (오른쪽일수록 저항이 작다)"); ax.set_ylabel(r"성장률 $\gamma\tau_A$")
ax.grid(True, which="major")
ax.text(2.2e5, 1.5e-3, "3/5 법칙 (이론식)", color=MUTED, fontsize=13.5, ha="left", va="bottom")
ax.annotate("", xy=(1.1e5, 9.3e-4), xytext=(2.1e5, 1.6e-3), arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9))
ax.text(1.5e3, 5.5e-5, "계산값 (점)\n" + rf"기울기에서 읽은 지수 {-slope:.3f}", color=INK, fontsize=13.5, ha="left", va="center", linespacing=1.4)
fig.tight_layout(); save(fig, "fig_r_base.png")

# ---------------- 2. 파수에 따른 성장률: 가장 빨리 자라는 모드가 무엇인지 보이는 작은 그림 ----------------
Sv = 1e6
i = int(np.argmin(abs(S - Sv))); j = int(np.argmin(abs(SS - Sv)))
fig, ax = plt.subplots(figsize=(4.2, 3.3))
ax.plot(k, G[i], color="#5b6b82", lw=2.2)
ax.plot([kk[j]], [gm[j]], "o", color=AQUA, ms=10, mec="white", mew=1.5, zorder=5)      # 3번 그림의 초록 선과 같은 색
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.0035, 1.2); ax.set_ylim(2e-5, 1.6e-3)
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
ax.set_xlabel(r"$ka$   (왼쪽일수록 파장이 길다)", fontsize=12.5); ax.set_ylabel(r"성장률 $\gamma\tau_A$", fontsize=12.5)
ax.tick_params(labelsize=11.5); ax.grid(True, which="major")
ax.annotate("가장 빨리\n자라는 모드", xy=(kk[j], gm[j]), xytext=(kk[j]*0.62, gm[j]*0.2), color=INK, fontsize=12.5, ha="center", va="top", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9, shrinkA=2, shrinkB=7))
ax.text(0.0045, 1.05e-3, r"$S=10^6$", color=MUTED, fontsize=12.5, ha="left", va="center")
print("fastest mode at S=1e6: ka = %.4f, gamma tau_A = %.3e" % (kk[j], gm[j]))
fig.tight_layout(); save(fig, "fig_r_ka.png")

# ---------------- 3. S에 따른 성장률: 세 가지 경우 (이 장의 중심 그림) ----------------
fig, ax = plt.subplots(figsize=(7.4, 3.75))
ax.plot(SL, g5, color=BLUE, lw=2.4); ax.plot(SL, g2, color=ORANGE, lw=2.4)
ax.plot(SS, gm, color=AQUA, lw=2.4); ax.plot(SS, gm, "o", color=AQUA, ms=7.5, mec="white", mew=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e3, 1e8); ax.set_ylim(8e-6, 4e-2)
ax.set_xlabel(r"$S$   (오른쪽일수록 저항이 작다)"); ax.set_ylabel(r"성장률 $\gamma\tau_A$")
ax.grid(True, which="major")
handles = [Line2D([], [], color=AQUA, lw=2.4, marker="o", ms=7.5, mec="white", mew=1.2), Line2D([], [], color=BLUE, lw=2.4), Line2D([], [], color=ORANGE, lw=2.4)]
labels = ["가장 빨리 자라는 모드:  지수 1/2", r"$ka=0.5$" + ":  지수 3/5", r"$ka=0.02$" + " (긴 파장):  1/3에서 3/5 쪽으로"]
ax.legend(handles, labels, loc="lower left", frameon=False, fontsize=13, handlelength=1.8, labelcolor=INK, borderaxespad=0.5)
fig.tight_layout(); save(fig, "fig_r_S.png")

# ---------------- 4. 지수의 지도 (발표의 중심 그림) ----------------
fig, ax = plt.subplots(figsize=(8.3, 5.3))
levels = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.58, 0.60]
cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fd", "#c6dcf8", "#84b9f3", "#257de0", "#0e3d7e"])
cols = [cmap(x) for x in np.linspace(0.08, 1, len(levels) - 1)]
cf = ax.contourf(k, S, P, levels=levels, colors=cols, extend="min"); cf.cmap.set_under("#f7f7f7")
ax.contour(k, S, P, levels=[0.58], colors="white", linewidths=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.004, 0.97); ax.set_ylim(1e3, 1e8)
ax.set_xticks([0.01, 0.1, 0.5]); ax.set_xticklabels(["0.01", "0.1", "0.5"])
ax.set_xlabel(r"$ka$   (왼쪽일수록 파장이 길다)"); ax.set_ylabel(r"$S$   (위쪽일수록 저항이 작다)")
cb = fig.colorbar(cf, ax=ax, pad=0.02, ticks=levels); cb.set_label(r"지수 $p$"); cb.outline.set_visible(False)
fig.tight_layout(); save(fig, "fig_r_map.png")

# ---------------- 5, 6. KDEMO (M3D-C1) ----------------
eta = np.array([4.96e-6, 9.92e-6, 1.98e-5, 3.97e-5, 7.94e-5, 1.59e-4])   # Ohm m
gam = np.array([830., 1320., 2024., 3030., 4414., 6257.])                # 1/s
dlt = np.array([19.3, 25.7, 33.9, 44.9, 59.0, 76.6])                     # mm
pg = np.polyfit(np.log(eta), np.log(gam), 1); pd = np.polyfit(np.log(eta), np.log(dlt), 1)
print("KDEMO exponents: gamma %.4f, delta %.4f" % (pg[0], pd[0]))
xx = np.array([eta[0]/1.25, eta[-1]*1.25]); mid = np.exp(np.mean(np.log(eta)))
for name, y, pfit, pref, ylab, lab, ylim in (
        ("fig_r_kg.png", gam, pg, 0.6, r"성장률 $\gamma$ (s$^{-1}$)", "3/5", (5e2, 1e4)),
        ("fig_r_kd.png", dlt, pd, 0.4, r"층의 폭 $\delta$ (mm)", "2/5", (13, 110))):
    fig, ax = plt.subplots(figsize=(4.7, 4.0))
    ymid = np.exp(np.mean(np.log(y)))
    ax.plot(xx, 0.72*ymid*(xx/mid)**pref, color=GREY, lw=1.4, ls=(0, (5, 3)))      # 기준 기울기 (보기 쉽게 아래로 옮겨 그림)
    ax.plot(xx, np.exp(np.polyval(pfit, np.log(xx))), color=BLUE, lw=2.0)
    ax.plot(eta, y, "o", color=BLUE, ms=8.5, mec="white", mew=1.3, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3.2e-6, 2.5e-4); ax.set_ylim(*ylim)
    ax.set_xlabel(r"저항 $\eta$ ($\Omega\,$m)"); ax.set_ylabel(ylab); ax.grid(True, which="major")
    if name == "fig_r_kd.png": ax.set_yticks([20, 50, 100]); ax.set_yticklabels(["20", "50", "100"]); ax.minorticks_off()
    ax.text(0.05, 0.93, f"계산값의 지수 {pfit[0]:.2f}", color=INK, fontsize=14, ha="left", va="top", transform=ax.transAxes)
    ax.text(0.05, 0.82, f"점선: 기울기 {lab} (기준)", color=MUTED, fontsize=12.5, ha="left", va="top", transform=ax.transAxes)
    fig.tight_layout(); save(fig, name)

# ---------------- 7. 실제 저항까지의 외삽 ----------------
e_, mp = 1.602176634e-19, 1.67262192e-27
Te = 2400.0*e_; mi = 2*mp; B_q2 = 6.95*6.76/7.92; eta_sp = 7.7e-9
rho_s = np.sqrt(mi*Te)/(e_*B_q2)*1e3                                     # mm
d_fit = lambda x: np.exp(np.polyval(pd, np.log(x))); d_real = d_fit(eta_sp)
print("rho_s %.3f mm, delta_real %.3f mm, gamma_real %.2f 1/s" % (rho_s, d_real, np.exp(np.polyval(pg, np.log(eta_sp)))))
print("gamma from lowest point with p = 3/5, 1/2, 1/3:", [round(gam[0]*(eta_sp/eta[0])**p, 1) for p in (0.6, 0.5, 1/3)])
fig, ax = plt.subplots(figsize=(6.6, 4.5))
xe = np.logspace(np.log10(eta_sp), np.log10(eta[0]), 50)
ax.axhspan(0.2, rho_s, color=ORANGE, alpha=0.10, lw=0); ax.axhline(rho_s, color=ORANGE, lw=2)
ax.plot(xe, d_fit(xe), color=BLUE, lw=2, ls=(0, (5, 3))); ax.plot(eta, d_fit(eta), color=BLUE, lw=2)
ax.plot(eta, dlt, "o", color=BLUE, ms=8.5, mec="white", mew=1.3, zorder=5)
ax.plot([eta_sp], [d_real], "o", ms=10, mfc="white", mec=BLUE, mew=2.2, zorder=6)
ax.axvline(eta_sp, color="#b0b0b0", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(2.5e-9, 4e-4); ax.set_ylim(0.2, 200)
ax.set_xlabel(r"저항 $\eta$ ($\Omega\,$m)"); ax.set_ylabel(r"층의 폭 $\delta$ (mm)"); ax.grid(True, which="major")
ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"])
ax.text(2.4e-5, 15, "계산한 범위", color=INK, fontsize=13.5, ha="left", va="top")
ax.text(1.6e-7, 9.5, "외삽", color=INK, fontsize=13.5, ha="right", va="bottom")
ax.text(1.3e-8, d_real*1.02, rf"$\delta\approx{d_real:.1f}$ mm", color=INK, fontsize=13.5, ha="left", va="center")
ax.text(3.3e-4, rho_s*1.22, rf"이온 음속 반지름 $\rho_s\approx{rho_s:.1f}$ mm", color=INK, fontsize=13, ha="right", va="bottom")
ax.text(3.3e-4, 0.42, "층이 이보다 얇으면 단일 유체 모형이 맞지 않는다", color=MUTED, fontsize=12, ha="right", va="center")
ax.text(eta_sp*1.15, 150, "실제 저항\n" + r"($T_e=2.4$ keV)", color=MUTED, fontsize=12.5, ha="left", va="top", linespacing=1.3)
fig.tight_layout(); save(fig, "fig_r_extrap.png")
print("ok")
