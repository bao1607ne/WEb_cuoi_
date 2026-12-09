import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error
import ipywidgets as w
from IPython.display import display, clear_output, HTML

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "axes.titleweight": "bold"})
C_AGE, C_BMI, C_BOTH = "#2a9d8f", "#e76f51", "#6a4c93"

def save(fig, name):
    """Lưu hình 200 dpi (chèn vào tiểu luận LaTeX) rồi hiển thị."""
    fig.savefig(name, dpi=130, bbox_inches="tight", facecolor="white"); plt.show()

URL = "https://drive.google.com/uc?export=download&id=1XIAeT2266zNl7c-TMUuMNJNjZMxE70sW"
try:
    raw = pd.read_csv("health.csv")
except FileNotFoundError:
    raw = pd.read_csv(URL)                      # tự tải nếu chưa upload file lên Colab

raw.columns = [c.strip().lower() for c in raw.columns]
raw = raw.rename(columns={"chol": "cholesterol", "cholesterol level": "cholesterol"})
df = raw[["age", "bmi", "cholesterol"]].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
N = len(df)
print(f"Số quan sát: {N}")
display(df.describe().round(2).T)

# %% 1. Phân tích tương quan --------------------------------------------------
def strength(r):
    a = abs(r)
    return "rất yếu" if a < .2 else "yếu" if a < .4 else "trung bình" if a < .6 else "khá mạnh" if a < .8 else "rất mạnh"

pairs = [("age", "cholesterol"), ("bmi", "cholesterol"), ("age", "bmi")]
rows = []
for a, b in pairs:
    r, p = stats.pearsonr(df[a], df[b]); rs, ps = stats.spearmanr(df[a], df[b])
    rows.append(dict(cặp=f"{a} – {b}", Pearson_r=r, p_Pearson=p, Spearman_ρ=rs, p_Spearman=ps,
                     mức_độ=("dương, " if r > 0 else "âm, ") + strength(r),
                     ý_nghĩa_thống_kê="có (p<0.05)" if p < .05 else "chưa đủ bằng chứng"))
corr_table = pd.DataFrame(rows).set_index("cặp")
display(corr_table.round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
cm = df.rename(columns={"age": "Tuổi", "bmi": "BMI", "cholesterol": "Cholesterol"}).corr()
sns.heatmap(cm, mask=np.triu(np.ones_like(cm, bool), 1), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, linewidths=2, linecolor="white", cbar_kws={"shrink": .8, "label": "hệ số tương quan Pearson"},
            annot_kws={"size": 15, "weight": "bold"}, ax=ax[0])
ax[0].set_title("Ma trận tương quan")
sc = ax[1].scatter(df.age, df.bmi, c=df.cholesterol, s=40 + 4 * (df.cholesterol - df.cholesterol.min()),
                   cmap="YlOrRd", edgecolor="k", linewidth=.6, alpha=.9)
plt.colorbar(sc, ax=ax[1], label="Cholesterol")
ax[1].set(xlabel="Tuổi", ylabel="BMI", title="Tuổi – BMI: màu và cỡ chấm = cholesterol")
plt.tight_layout(); save(fig, "hinh_ch4_1_tuong_quan.png")

g = sns.pairplot(df.rename(columns={"age": "Tuổi", "bmi": "BMI", "cholesterol": "Cholesterol"}), kind="reg",
                 diag_kind="kde", corner=True, height=2.6,
                 plot_kws=dict(scatter_kws=dict(s=45, alpha=.85, edgecolor="white"), line_kws=dict(color="#e63946")),
                 diag_kws=dict(fill=True, color="#457b9d"))
g.figure.suptitle("Biểu đồ cặp: quan hệ giữa từng cặp biến", y=1.02, fontweight="bold"); save(g.figure, "hinh_ch4_2_pairplot.png")

# %% 2. Ba mô hình hồi quy ------------------------------------------------------
y = df["cholesterol"]
SPECS = {"Cholesterol = f(Tuổi)": ["age"], "Cholesterol = f(BMI)": ["bmi"],
         "Cholesterol = f(Tuổi, BMI)": ["age", "bmi"]}
COLORS = dict(zip(SPECS, [C_AGE, C_BMI, C_BOTH]))

def fit_model(features):
    """Huấn luyện bằng scikit-learn + suy diễn thống kê (SE, p-value, CI, F-test)."""
    X = df[features]
    m = LinearRegression().fit(X, y)
    A = np.column_stack([np.ones(N), X.values]); beta = np.r_[m.intercept_, m.coef_]
    k = len(features); dfr = N - k - 1
    res = y.values - A @ beta; s2 = res @ res / dfr
    inv = np.linalg.inv(A.T @ A); se = np.sqrt(s2 * np.diag(inv))
    t = beta / se; p = 2 * stats.t.sf(np.abs(t), dfr); tc = stats.t.ppf(.975, dfr)
    r2 = m.score(X, y); adj = 1 - (1 - r2) * (N - 1) / dfr
    F = (r2 / k) / ((1 - r2) / dfr); pF = stats.f.sf(F, k, dfr)
    pred_loo = cross_val_predict(LinearRegression(), X, y, cv=LeaveOneOut())
    coef = pd.DataFrame({"hệ số": beta, "SE": se, "p-value": p, "CI 95% dưới": beta - tc * se,
                         "CI 95% trên": beta + tc * se}, index=["(hệ số chặn)"] + features)
    return dict(model=m, feats=features, A=A, inv=inv, s2=s2, dfr=dfr, tc=tc, r2=r2, adj=adj, F=F, pF=pF,
                rmse=np.sqrt(s2 * dfr / N), pred_loo=pred_loo, r2_loo=r2_score(y, pred_loo),
                rmse_loo=mean_squared_error(y, pred_loo) ** 0.5, coef=coef, resid=res, fitted=A @ beta)

R = {name: fit_model(f) for name, f in SPECS.items()}
m_age, m_bmi, m_both = (R[n]["model"] for n in SPECS)

summary = pd.DataFrame({n: {"R²": r["r2"], "R² hiệu chỉnh": r["adj"], "p (kiểm định F)": r["pF"],
                            "RMSE (huấn luyện)": r["rmse"], "RMSE (LOO)": r["rmse_loo"], "R² (LOO)": r["r2_loo"]}
                        for n, r in R.items()}).T
print("\nSO SÁNH BA MÔ HÌNH (LOO = kiểm định chéo bỏ-một, đánh giá trung thực nhất khi n nhỏ)")
display(summary.round(3).style.background_gradient(cmap="Greens", subset=["R² hiệu chỉnh", "R² (LOO)"])
        .background_gradient(cmap="Reds_r", subset=["RMSE (LOO)"]).format("{:.3f}"))
for n, r in R.items():
    print(f"\n{n}"); display(r["coef"].round(4))
vif = 1 / (1 - stats.pearsonr(df.age, df.bmi)[0] ** 2)
print(f"\nHệ số phóng đại phương sai VIF(tuổi, BMI) = {vif:.2f}  ->",
      "đa cộng tuyến thấp, hai biến bổ sung thông tin cho nhau." if vif < 5 else "đa cộng tuyến đáng kể, cần thận trọng khi diễn giải hệ số.")
best = summary["RMSE (LOO)"].idxmin()
print(f"Mô hình dự đoán tốt nhất theo RMSE(LOO): {best}  (R² hiệu chỉnh = {summary.loc[best, 'R² hiệu chỉnh']:.3f})")

# %% 3. Biểu đồ hồi quy -------------------------------------------------------
def band(ax, name, xlabel):
    r = R[name]; f = r["feats"][0]
    xg = np.linspace(df[f].min() - .05 * np.ptp(df[f]), df[f].max() + .05 * np.ptp(df[f]), 200)
    Ag = np.column_stack([np.ones_like(xg), xg]); yh = Ag @ r["coef"]["hệ số"].values
    h = np.einsum("ij,jk,ik->i", Ag, r["inv"], Ag)
    ci = r["tc"] * np.sqrt(r["s2"] * h); pi = r["tc"] * np.sqrt(r["s2"] * (1 + h))
    col = COLORS[name]
    ax.fill_between(xg, yh - pi, yh + pi, color=col, alpha=.10, label="Khoảng dự đoán 95%")
    ax.fill_between(xg, yh - ci, yh + ci, color=col, alpha=.28, label="Khoảng tin cậy 95% của đường hồi quy")
    ax.plot(xg, yh, color=col, lw=2.6, label="Đường hồi quy")
    ax.scatter(df[f], y, s=60, color="white", edgecolor=col, linewidth=2, zorder=5, label="Dữ liệu")
    b0, b1 = r["coef"]["hệ số"].values; p1 = r["coef"]["p-value"].values[1]
    ax.set(xlabel=xlabel, ylabel="Cholesterol")
    ax.set_title(f"{name}\ny = {b0:.1f} {b1:+.2f}·x   |   R² = {r['r2']:.2f},  p = {p1:.3g}", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

def contour_map(ax, point=None, cax=True):
    ag = np.linspace(df.age.min() - 3, df.age.max() + 3, 120); bg = np.linspace(df.bmi.min() - 1.5, df.bmi.max() + 1.5, 120)
    AA, BB = np.meshgrid(ag, bg)
    Z = m_both.predict(pd.DataFrame({"age": AA.ravel(), "bmi": BB.ravel()})).reshape(AA.shape)
    vmin, vmax = min(Z.min(), y.min()), max(Z.max(), y.max())
    cf = ax.contourf(AA, BB, Z, levels=14, cmap="YlOrRd", vmin=vmin, vmax=vmax, alpha=.92)
    ax.contour(AA, BB, Z, levels=14, colors="white", linewidths=.5, alpha=.6)
    ax.scatter(df.age, df.bmi, c=y, cmap="YlOrRd", vmin=vmin, vmax=vmax, s=75, edgecolor="k", linewidth=1.2, zorder=5)
    if cax: plt.colorbar(cf, ax=ax, label="Cholesterol dự đoán (nền) / thực tế (chấm)")
    if point is not None:
        ax.scatter(*point, marker="*", s=520, color="#1d3557", edgecolor="white", linewidth=1.8, zorder=9, label="Bạn")
        ax.legend(loc="upper left")
    ax.set(xlabel="Tuổi", ylabel="BMI", title="Bản đồ cholesterol dự đoán theo (Tuổi, BMI)")

fig = plt.figure(figsize=(15, 10.5)); gs = GridSpec(2, 2, figure=fig, hspace=.32, wspace=.22)
band(fig.add_subplot(gs[0, 0]), "Cholesterol = f(Tuổi)", "Tuổi")
band(fig.add_subplot(gs[0, 1]), "Cholesterol = f(BMI)", "BMI")
a3 = fig.add_subplot(gs[1, 0], projection="3d")
ag = np.linspace(df.age.min(), df.age.max(), 25); bg = np.linspace(df.bmi.min(), df.bmi.max(), 25)
AA, BB = np.meshgrid(ag, bg)
ZZ = m_both.predict(pd.DataFrame({"age": AA.ravel(), "bmi": BB.ravel()})).reshape(AA.shape)
a3.plot_surface(AA, BB, ZZ, cmap="YlOrRd", alpha=.55, edgecolor="none")
fit_both = R["Cholesterol = f(Tuổi, BMI)"]["fitted"]
for ai, bi, yi, fi in zip(df.age, df.bmi, y, fit_both):
    a3.plot([ai, ai], [bi, bi], [fi, yi], color="#2a9d8f" if yi >= fi else "#d62828", lw=1.8, alpha=.9)
a3.scatter(df.age, df.bmi, y, s=55, color="white", edgecolor=C_BOTH, linewidth=2, depthshade=False)
a3.set(xlabel="Tuổi", ylabel="BMI", zlabel="Cholesterol"); a3.view_init(24, -58)
b = R["Cholesterol = f(Tuổi, BMI)"]["coef"]["hệ số"].values
a3.set_title(f"Mặt phẳng hồi quy 2 biến\nchol = {b[0]:.1f} {b[1]:+.2f}·tuổi {b[2]:+.2f}·BMI  (R² hc = {R['Cholesterol = f(Tuổi, BMI)']['adj']:.2f})", fontsize=11)
contour_map(fig.add_subplot(gs[1, 1]))
fig.suptitle("Ba mô hình hồi quy tuyến tính của cholesterol", fontsize=17, fontweight="bold", y=.97)
save(fig, "hinh_ch4_3_hoi_quy.png")

# %% 4. Chẩn đoán mô hình -----------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6)); pad = .12 * np.ptp(y); lo, hi = y.min() - pad, y.max() + pad   # biên theo thang dữ liệu
for a, (name, r) in zip(axs[0], R.items()):
    a.plot([lo, hi], [lo, hi], "--", color="gray", lw=1.4, label="dự đoán hoàn hảo")
    a.scatter(y, r["pred_loo"], s=70, color=COLORS[name], edgecolor="white", linewidth=1.4, zorder=3)
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Cholesterol thực tế", ylabel="Dự đoán (LOO)")
    a.set_title(f"{name}\nR²(LOO) = {r['r2_loo']:.2f},  RMSE(LOO) = {r['rmse_loo']:.1f}", fontsize=10.5)
rb = R["Cholesterol = f(Tuổi, BMI)"]
axs[1, 0].axhline(0, color="gray", ls="--"); axs[1, 0].scatter(rb["fitted"], rb["resid"], s=70, color=C_BOTH, edgecolor="white")
axs[1, 0].set(xlabel="Giá trị dự đoán", ylabel="Phần dư", title="Phần dư theo giá trị dự đoán (mô hình 2 biến)")
(osm, osr), (sl, ic, rr) = stats.probplot(rb["resid"], dist="norm")
axs[1, 1].scatter(osm, osr, s=60, color=C_BOTH, edgecolor="white"); axs[1, 1].plot(osm, sl * np.asarray(osm) + ic, color="#e63946")
sh_p = stats.shapiro(rb["resid"]).pvalue
axs[1, 1].set(xlabel="Phân vị lý thuyết", ylabel="Phân vị phần dư", title=f"Q–Q plot phần dư (Shapiro–Wilk p = {sh_p:.2f})")
bars = axs[1, 2].bar([n.replace("Cholesterol = ", "") for n in R], summary["R² hiệu chỉnh"], color=list(COLORS.values()), alpha=.9)
axs[1, 2].bar_label(bars, fmt="%.2f", fontweight="bold"); axs[1, 2].axhline(0, color="k", lw=.8)
axs[1, 2].set(ylabel="R² hiệu chỉnh", title="So sánh sức giải thích của ba mô hình")
fig.suptitle("Chẩn đoán và so sánh mô hình", fontsize=16, fontweight="bold"); plt.tight_layout(); save(fig, "hinh_ch4_4_chan_doan.png")

# %% 5. Widget tính chỉ số BMI -------------------------------------------------
BMI_BANDS = [(0, 18.5, "Thiếu cân (Underweight)", "Thấp", "#4cc9f0"),
             (18.5, 25, "Bình thường (Normal)", "Trung bình", "#43aa8b"),
             (25, 30, "Thừa cân (Overweight)", "Tăng nhẹ", "#f9c74f"),
             (30, 35, "Béo phì độ I (Obese I)", "Vừa", "#f8961e"),
             (35, 40, "Béo phì độ II (Obese II)", "Nặng", "#f3722c"),
             (40, 99, "Béo phì độ III (Obese III)", "Rất nặng", "#d62828")]

def bmi_of(h_cm, kg): return kg / (h_cm / 100) ** 2
def bmi_band(b): return next(x for x in BMI_BANDS if x[0] <= b < x[1])

def bmi_gauge(ax, b):
    lo, hi = 12, 45
    for s, e, name, _risk, col in BMI_BANDS:
        ax.barh(0, min(e, hi) - max(s, lo), left=max(s, lo), color=col, edgecolor="white", height=.5)
        ax.text((max(s, lo) + min(e, hi)) / 2, -.52, name.split(" (")[0].replace("Béo phì ", "Béo phì\n"), ha="center", va="top", fontsize=7.5)
    bc = float(np.clip(b, lo + .3, hi - .3))
    ax.scatter(bc, .42, marker="v", s=380, color="#1d3557", zorder=5); ax.text(bc, .72, f"{b:.1f}", ha="center", fontsize=15, fontweight="bold", color="#1d3557")
    for t in (18.5, 25, 30, 35, 40): ax.text(t, .3, f"{t:g}", ha="center", va="bottom", fontsize=8, color="#444")
    ax.set(xlim=(lo, hi), ylim=(-1.1, 1.1)); ax.axis("off")

h_cm = w.FloatSlider(value=170, min=120, max=220, step=.5, description="Cao (cm):", continuous_update=False, layout=w.Layout(width="420px"))
kg_ = w.FloatSlider(value=60, min=30, max=200, step=.5, description="Nặng (kg):", continuous_update=False, layout=w.Layout(width="420px"))
out_bmi = w.Output()

def refresh_bmi(_=None):
    b = bmi_of(h_cm.value, kg_.value); _, _, name, risk, col = bmi_band(b)
    lo_kg, hi_kg = 18.5 * (h_cm.value / 100) ** 2, 24.9 * (h_cm.value / 100) ** 2
    adv = ("Cân nặng nằm trong khoảng khỏe mạnh." if lo_kg <= kg_.value <= hi_kg else
           f"Cần {'giảm' if kg_.value > hi_kg else 'tăng'} khoảng {abs(kg_.value - (hi_kg if kg_.value > hi_kg else lo_kg)):.1f} kg để về vùng bình thường.")
    with out_bmi:
        clear_output(wait=True)
        display(HTML(f"<div style='border-left:8px solid {col};padding:10px 16px;background:#f7f7f9;border-radius:6px;font-family:sans-serif'>"
                     f"<div style='font-size:34px;font-weight:700;color:#1d3557'>BMI = {b:.1f} <span style='font-size:16px;color:{col}'>kg/m²</span></div>"
                     f"<div style='font-size:17px'><b>{name}</b> · nguy cơ sức khỏe: <b>{risk}</b></div>"
                     f"<div style='color:#555;margin-top:4px'>Cân nặng lý tưởng cho chiều cao này: <b>{lo_kg:.1f} – {hi_kg:.1f} kg</b>. {adv}</div></div>"))
        fig, ax = plt.subplots(figsize=(9, 1.9)); bmi_gauge(ax, b); plt.show()

for c in (h_cm, kg_): c.observe(refresh_bmi, names="value")
bmi_widget = w.VBox([w.HTML("<h3>Máy tính chỉ số BMI</h3>"), h_cm, kg_, out_bmi])

# %% 6. Widget dự đoán cholesterol ---------------------------------------------
UNIT = "mg/dL" if y.median() > 100 else "mmol/L" if y.median() < 20 else None          # đoán đơn vị từ thang giá trị
THR = {"mg/dL": (200, 240), "mmol/L": (5.2, 6.2)}.get(UNIT)                        # ngưỡng cholesterol toàn phần
age_w = w.IntSlider(value=int(df.age.median()), min=10, max=90, description="Tuổi:", continuous_update=False, layout=w.Layout(width="420px"))
h2 = w.FloatSlider(value=170, min=120, max=220, step=.5, description="Cao (cm):", continuous_update=False, layout=w.Layout(width="420px"))
kg2 = w.FloatSlider(value=65, min=30, max=200, step=.5, description="Nặng (kg):", continuous_update=False, layout=w.Layout(width="420px"))
out_ch = w.Output()

def predict_chol(age, h, kg):
    b = bmi_of(h, kg); x = np.array([1, age, b]); r = R["Cholesterol = f(Tuổi, BMI)"]
    yh = float(m_both.predict(pd.DataFrame([[age, b]], columns=["age", "bmi"]))[0])
    half = r["tc"] * np.sqrt(r["s2"] * (1 + x @ r["inv"] @ x))
    return b, yh, half

def refresh_chol(_=None):
    b, yh, half = predict_chol(age_w.value, h2.value, kg2.value); _, _, name, _risk, col = bmi_band(b)
    out_of = not (df.age.min() <= age_w.value <= df.age.max() and df.bmi.min() <= b <= df.bmi.max())
    warn = (f"<div style='color:#b23;margin-top:6px'>⚠ Tuổi/BMI nằm ngoài vùng dữ liệu huấn luyện (tuổi {df.age.min():.0f}–{df.age.max():.0f}, "
            f"BMI {df.bmi.min():.1f}–{df.bmi.max():.1f}) nên đây là ngoại suy, độ tin cậy thấp.</div>") if out_of else ""
    ref = ""
    if THR:
        lv = (f"mong muốn (<{THR[0]})" if yh < THR[0] else f"giáp ranh cao ({THR[0]}–{THR[1]})" if yh < THR[1] else f"cao (≥{THR[1]})")
        ref = f"<div style='color:#555'>Nếu là cholesterol toàn phần ({UNIT}), giá trị này ở mức <b>{lv}</b>.</div>"
    with out_ch:
        clear_output(wait=True)
        display(HTML(f"<div style='border-left:8px solid {C_BOTH};padding:10px 16px;background:#f7f7f9;border-radius:6px;font-family:sans-serif'>"
                     f"<div style='font-size:34px;font-weight:700;color:{C_BOTH}'>≈ {yh:.1f}"
                     f"<span style='font-size:16px;color:#555'> &nbsp;± {half:.1f} (khoảng dự đoán 95%)</span></div>"
                     f"<div>BMI tính được: <b>{b:.1f}</b> – <span style='color:{col}'><b>{name}</b></span></div>{ref}{warn}"
                     f"<div style='color:#888;margin-top:6px;font-size:12px'>Ước lượng thống kê từ {N} quan sát, không phải chẩn đoán y tế.</div></div>"))
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
        contour_map(ax[0], point=(age_w.value, b))
        ax[1].errorbar([0], [yh], yerr=[[half], [half]], fmt="o", color=C_BOTH, ms=12, capsize=9, lw=2.5, label="Dự đoán ± 95%")
        ax[1].axhspan(y.mean() - y.std(), y.mean() + y.std(), color="gray", alpha=.15, label="Trung bình dữ liệu ± 1 SD")
        ax[1].axhline(y.mean(), color="gray", ls="--", lw=1)
        ax[1].set(xlim=(-1, 1), xticks=[], ylabel="Cholesterol", title="Dự đoán so với mặt bằng dữ liệu"); ax[1].legend(loc="upper right", fontsize=8)
        plt.tight_layout(); plt.show()

for c in (age_w, h2, kg2): c.observe(refresh_chol, names="value")
chol_widget = w.VBox([w.HTML("<h3>Dự đoán cholesterol từ chiều cao, cân nặng, tuổi</h3>"), age_w, h2, kg2, out_ch])

tabs = w.Tab([bmi_widget, chol_widget]); tabs.set_title(0, "Tính BMI"); tabs.set_title(1, "Dự đoán Cholesterol")
display(tabs); refresh_bmi(); refresh_chol()


# %% 7. Xuất hình ví dụ cho widget và số liệu cho tiểu luận LaTeX -------------------
def tex_p(p): return "$p<0.001$" if p < .001 else f"$p={p:.3f}$"
def esc(t): return t.replace("%", "\\%").replace("_", "\\_")

# ví dụ minh họa cho widget (người 30 tuổi, cao 170 cm, nặng 65 kg)
EX_AGE, EX_H, EX_KG = 30, 170.0, 65.0
b_ex, y_ex, half_ex = predict_chol(EX_AGE, EX_H, EX_KG)
fig, ax = plt.subplots(figsize=(9, 1.9)); bmi_gauge(ax, b_ex); fig.savefig("hinh_ch4_5_widget_bmi.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
contour_map(ax[0], point=(EX_AGE, b_ex))
ax[1].errorbar([0], [y_ex], yerr=[[half_ex], [half_ex]], fmt="o", color=C_BOTH, ms=12, capsize=9, lw=2.5, label="Dự đoán ± 95%")
ax[1].axhspan(y.mean() - y.std(), y.mean() + y.std(), color="gray", alpha=.15, label="Trung bình dữ liệu ± 1 SD"); ax[1].axhline(y.mean(), color="gray", ls="--", lw=1)
ax[1].set(xlim=(-1, 1), xticks=[], ylabel="Cholesterol", title="Dự đoán so với mặt bằng dữ liệu"); ax[1].legend(loc="upper right", fontsize=8)
plt.tight_layout(); fig.savefig("hinh_ch4_6_widget_cholesterol.png", dpi=130, bbox_inches="tight", facecolor="white"); plt.close(fig)

names = list(R); both = R[names[2]]
K = {"nObs": N, "ageMin": f"{df.age.min():.0f}", "ageMax": f"{df.age.max():.0f}", "bmiMin": f"{df.bmi.min():.1f}", "bmiMax": f"{df.bmi.max():.1f}",
     "cholMean": f"{y.mean():.1f}", "cholSD": f"{y.std():.1f}", "cholMin": f"{y.min():.0f}", "cholMax": f"{y.max():.0f}",
     "vif": f"{vif:.2f}", "bestModel": esc(best.replace("Cholesterol = ", "")), "bestAdj": f"{summary.loc[best, 'R² hiệu chỉnh']:.2f}"}
for key, (a, b2) in zip(["AgeChol", "BmiChol", "AgeBmi"], pairs):
    rr = corr_table.loc[f"{a} – {b2}"]
    K["r" + key] = f"{rr.Pearson_r:.2f}"; K["p" + key] = tex_p(rr.p_Pearson); K["rho" + key] = f"{rr.Spearman_ρ:.2f}"
    K["txt" + key] = esc(f"{rr.mức_độ}; " + ("có ý nghĩa thống kê" if rr.p_Pearson < .05 else "chưa đủ bằng chứng thống kê ở mức 5%"))
rows = []
for n_, r_ in R.items():
    rows.append(f"{esc(n_.replace('Cholesterol = ', ''))} & {r_['r2']:.3f} & {r_['adj']:.3f} & {r_['pF']:.4f} & {r_['rmse']:.2f} & {r_['rmse_loo']:.2f} & {r_['r2_loo']:.3f} \\\\")
K["tabModels"] = " ".join(rows)
cf = both["coef"]; rows = []
for nm, rw in cf.iterrows():
    rows.append(f"{esc(nm)} & {rw['hệ số']:.3f} & {rw['SE']:.3f} & {rw['p-value']:.4f} & [{rw['CI 95% dưới']:.2f};\\ {rw['CI 95% trên']:.2f}] \\\\")
K["tabCoef"] = " ".join(rows)
bv = cf["hệ số"].values
K["b0"], K["b1"], K["b2"] = f"{bv[0]:.2f}", f"{bv[1]:.3f}", f"{bv[2]:.3f}"
K["rBoth"], K["adjBoth"], K["pFBoth"] = f"{both['r2']:.3f}", f"{both['adj']:.3f}", tex_p(both["pF"])
K["unit"] = UNIT or "đơn vị gốc"; K["cholMin"] = f"{y.min():.1f}"; K["cholMax"] = f"{y.max():.1f}"
for tag, nm in zip(["Age", "Bmi", "Both"], names):
    K["adj" + tag], K["r2" + tag], K["r2Loo" + tag], K["rmseLoo" + tag] = (f"{R[nm]['adj']:.3f}", f"{R[nm]['r2']:.3f}", f"{R[nm]['r2_loo']:.3f}", f"{R[nm]['rmse_loo']:.3f}")
cb_ = both["coef"]
K["pBmiBoth"], K["pAgeBoth"] = f"{cb_['p-value'].iloc[2]:.2f}", ("$<0.001$" if cb_["p-value"].iloc[1] < .001 else f"{cb_['p-value'].iloc[1]:.3f}")
K["ciBmiLo"], K["ciBmiHi"] = f"{cb_['CI 95% dưới'].iloc[2]:.2f}", f"{cb_['CI 95% trên'].iloc[2]:.2f}"
K["rmseLoo"] = f"{both['rmse_loo']:.2f}"; K["shapiroP"] = f"{sh_p:.2f}"
K["exAge"], K["exH"], K["exKg"] = EX_AGE, f"{EX_H:.0f}", f"{EX_KG:.0f}"
K["exBmi"], K["exChol"], K["exHalf"] = f"{b_ex:.1f}", f"{y_ex:.1f}", f"{half_ex:.1f}"
K["exBand"] = esc(bmi_band(b_ex)[2].split(" (")[0])
with open("ketqua_ch4.tex", "w", encoding="utf-8") as f:
    for k, v in K.items(): f.write("\\setKQ{%s}{%s}\n" % (k, v))
print("Đã ghi ketqua_ch4.tex và các hình hinh_ch4_*.png")


# %% 8. Ảnh giao diện của hai widget (dựng lại bằng Matplotlib để đưa vào tiểu luận) ---------
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

def _tab_header(ax, active):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for i, (txt, x0) in enumerate((("Tính BMI", 0.0), ("Dự đoán Cholesterol", 0.18))):
        on = (i == active)
        ax.add_patch(Rectangle((x0, 0.1), 0.17 if i == 0 else 0.26, 0.85, facecolor="white" if on else "#eceff4", edgecolor="#bbbbbb"))
        ax.text(x0 + (0.085 if i == 0 else 0.13), 0.52, txt, ha="center", va="center", fontsize=11, fontweight="bold" if on else "normal", color="#1d3557" if on else "#666")
    ax.plot([0, 1], [0.1, 0.1], color="#bbbbbb", lw=1)

def _title(ax, text):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.text(0.01, 0.4, text, fontsize=14, fontweight="bold", va="center")

def _sliders(ax, items):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    n_ = len(items)
    for k, (lab, val, lo, hi, txt) in enumerate(items):
        y = 1 - (k + 0.5) / n_
        ax.text(0.01, y, lab, fontsize=11, va="center")
        x0, x1 = 0.17, 0.80; fx = x0 + (x1 - x0) * (val - lo) / (hi - lo)
        ax.plot([x0, x1], [y, y], color="#d0d0d0", lw=5, solid_capstyle="round")
        ax.plot([x0, fx], [y, y], color="#2f7bd9", lw=5, solid_capstyle="round")
        ax.add_patch(Circle((fx, y), 0.014, color="#2f7bd9", zorder=5)); ax.add_patch(Circle((fx, y), 0.006, color="white", zorder=6))
        ax.add_patch(Rectangle((0.83, y - 0.09), 0.14, 0.18, facecolor="white", edgecolor="#999"))
        ax.text(0.90, y, txt, ha="center", va="center", fontsize=10.5)

def _card(ax, color, big, lines):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#f7f7f9", edgecolor="none"))
    ax.add_patch(Rectangle((0, 0), 0.012, 1, facecolor=color, edgecolor="none"))
    ax.text(0.03, 0.74, big, fontsize=21, fontweight="bold", color=color if color != "#f9c74f" else "#1d3557", va="center")
    for i, (t, c) in enumerate(lines):
        ax.text(0.03, 0.46 - i * 0.2, t, fontsize=10.5, color=c, va="center")

# --- widget BMI
b_ = bmi_of(EX_H, EX_KG); nm_, rk_, col_ = bmi_band(b_)[2], bmi_band(b_)[3], bmi_band(b_)[4]
lo_k, hi_k = 18.5 * (EX_H / 100) ** 2, 24.9 * (EX_H / 100) ** 2
fig = plt.figure(figsize=(9.5, 6.2), facecolor="white")
gs = GridSpec(5, 1, figure=fig, height_ratios=[0.5, 0.45, 1.5, 1.5, 1.2], hspace=0.12, left=0.03, right=0.97, top=0.97, bottom=0.03)
_tab_header(fig.add_subplot(gs[0]), 0)
_title(fig.add_subplot(gs[1]), "Máy tính chỉ số BMI")
_sliders(fig.add_subplot(gs[2]), [("Cao (cm):", EX_H, 120, 220, f"{EX_H:.1f}"), ("Nặng (kg):", EX_KG, 30, 200, f"{EX_KG:.1f}")])
_card(fig.add_subplot(gs[3]), col_, f"BMI = {b_:.1f}  kg/m²",
      [(f"{nm_}  ·  nguy cơ sức khỏe: {rk_}", "#222"), (f"Cân nặng lý tưởng cho chiều cao này: {lo_k:.1f} – {hi_k:.1f} kg. Cân nặng nằm trong khoảng khỏe mạnh.", "#555")])
bmi_gauge(fig.add_subplot(gs[4]), b_)
fig.savefig("hinh_ch4_7_giao_dien_bmi.png", dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)

# --- widget cholesterol
fig = plt.figure(figsize=(12, 8.6), facecolor="white")
gs = GridSpec(5, 2, figure=fig, height_ratios=[0.4, 0.4, 1.35, 1.25, 2.6], width_ratios=[1.25, 1], hspace=0.2, wspace=0.22, left=0.04, right=0.97, top=0.97, bottom=0.05)
_tab_header(fig.add_subplot(gs[0, :]), 1)
_title(fig.add_subplot(gs[1, :]), "Dự đoán cholesterol từ chiều cao, cân nặng, tuổi")
_sliders(fig.add_subplot(gs[2, :]), [("Tuổi:", EX_AGE, 10, 90, f"{EX_AGE}"), ("Cao (cm):", EX_H, 120, 220, f"{EX_H:.1f}"), ("Nặng (kg):", EX_KG, 30, 200, f"{EX_KG:.1f}")])
thr_txt = ""
if THR:
    lv_ = (f"mong muốn (<{THR[0]})" if y_ex < THR[0] else f"giáp ranh cao ({THR[0]}–{THR[1]})" if y_ex < THR[1] else f"cao (≥{THR[1]})")
    thr_txt = f"Nếu là cholesterol toàn phần ({UNIT}), giá trị này ở mức {lv_}."
_card(fig.add_subplot(gs[3, :]), C_BOTH, f"≈ {y_ex:.2f}   ± {half_ex:.2f}  (khoảng dự đoán 95%)",
      [(f"BMI tính được: {b_ex:.1f} – {bmi_band(b_ex)[2]}", "#222"), (thr_txt, "#555"), (f"Ước lượng thống kê từ {N} quan sát, không phải chẩn đoán y tế.", "#888")])
contour_map(fig.add_subplot(gs[4, 0]), point=(EX_AGE, b_ex))
a_ = fig.add_subplot(gs[4, 1])
a_.errorbar([0], [y_ex], yerr=[[half_ex], [half_ex]], fmt="o", color=C_BOTH, ms=12, capsize=9, lw=2.5, label="Dự đoán ± 95%")
a_.axhspan(y.mean() - y.std(), y.mean() + y.std(), color="gray", alpha=.15, label="Trung bình dữ liệu ± 1 SD"); a_.axhline(y.mean(), color="gray", ls="--", lw=1)
a_.set(xlim=(-1, 1), xticks=[], ylabel="Cholesterol", title="Dự đoán so với mặt bằng dữ liệu"); a_.legend(loc="upper right", fontsize=8)
fig.savefig("hinh_ch4_8_giao_dien_cholesterol.png", dpi=110, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("Đã ghi hinh_ch4_7_giao_dien_bmi.png và hinh_ch4_8_giao_dien_cholesterol.png")
