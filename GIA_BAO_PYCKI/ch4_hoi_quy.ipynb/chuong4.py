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
plt.tight_layout(); plt.show()

g = sns.pairplot(df.rename(columns={"age": "Tuổi", "bmi": "BMI", "cholesterol": "Cholesterol"}), kind="reg",
                 diag_kind="kde", corner=True, height=2.6,
                 plot_kws=dict(scatter_kws=dict(s=45, alpha=.85, edgecolor="white"), line_kws=dict(color="#e63946")),
                 diag_kws=dict(fill=True, color="#457b9d"))
g.figure.suptitle("Biểu đồ cặp: quan hệ giữa từng cặp biến", y=1.02, fontweight="bold"); plt.show()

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
plt.show()

# %% 4. Chẩn đoán mô hình -----------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6)); lo, hi = y.min() - 10, y.max() + 10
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
fig.suptitle("Chẩn đoán và so sánh mô hình", fontsize=16, fontweight="bold"); plt.tight_layout(); plt.show()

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
mg = y.median() > 100                                                    # đoán đơn vị mg/dL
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
    if mg:
        lv = "mong muốn (<200)" if yh < 200 else "giáp ranh cao (200–239)" if yh < 240 else "cao (≥240)"
        ref = f"<div style='color:#555'>Đối chiếu ngưỡng cholesterol toàn phần (mg/dL): <b>{lv}</b>.</div>"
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
