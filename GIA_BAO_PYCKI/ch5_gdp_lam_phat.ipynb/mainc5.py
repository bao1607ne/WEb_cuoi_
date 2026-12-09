# -*- coding: utf-8 -*-
"""
CHƯƠNG 5 - LẠM PHÁT VÀ TĂNG TRƯỞNG GDP Ở VIỆT NAM (seaborn)
------------------------------------------------------------
Năm biểu đồ, mỗi biểu đồ trả lời một câu hỏi và được lưu thành PNG 200 dpi (dùng cho LaTeX):
  Hình 1  Hai chuỗi diễn biến thế nào qua thời gian, và các cú sốc lớn rơi vào đâu?
  Hình 2  Lạm phát cao có đi kèm tăng trưởng thấp không? (phân loại 4 góc phần tư)
  Hình 3  Có độ trễ không? Tương quan chéo và tương quan trượt theo thời gian.
  Hình 4  Từng giai đoạn khác nhau ra sao? (phân phối theo giai đoạn)
  Hình 5  Bản đồ nhiệt từng năm (mức cao/thấp so với trung bình).
Cuối cùng in "Nhận xét tự động" - mọi con số đều tính từ dữ liệu, không gõ tay.

Hai tệp dữ liệu: cột 1 = năm, cột 2 = giá trị (%). Tên cột tự nhận diện theo vị trí.
"""
# %% 0. Thư viện, giao diện, dữ liệu
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

C_G, C_I = "#127475", "#e4572e"                                   # GDP: xanh ngọc, lạm phát: cam đỏ
PERIODS = [(1996, 2004, "1996–2004"), (2005, 2011, "2005–2011"), (2012, 2019, "2012–2019"), (2020, 2024, "2020–2024")]
PCOL = dict(zip([p[2] for p in PERIODS], ["#6c8ebf", "#d9534f", "#2a9d8f", "#9b5de5"]))
sns.set_theme(style="whitegrid", context="talk", font_scale=.72,
              rc={"axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e6e8ee",
                  "axes.titleweight": "bold", "axes.titlesize": 14, "figure.dpi": 100})

URL_G = "https://drive.google.com/uc?export=download&id=1w65--lYa1raiskFg5RwFGwGOJY-ryBZ3"
URL_I = "https://drive.google.com/uc?export=download&id=1i6ne9zzngcchlBoOfIo5bqmSRhRR1uRo"

def load(path, url, name):
    try: d = pd.read_csv(path)
    except FileNotFoundError: d = pd.read_csv(url)
    d = d.iloc[:, :2].copy(); d.columns = ["year", name]
    d[name] = pd.to_numeric(d[name].astype(str).str.replace(",", ".").str.replace("%", ""), errors="coerce")
    d["year"] = pd.to_numeric(d["year"], errors="coerce").astype(int)
    return d.dropna().sort_values("year").reset_index(drop=True)

gdp_all = load("vietnam_gdp_growth_1985_2024.csv", URL_G, "gdp")      # 1985–2024: dùng cho dòng thời gian
inf = load("vietnam_inflation_1996_2024.csv", URL_I, "inflation")
data = gdp_all.merge(inf, on="year")                                  # 1996–2024: dùng cho phân tích chung
data["period"] = pd.cut(data.year, [p[0] - .5 for p in PERIODS] + [PERIODS[-1][1] + .5], labels=[p[2] for p in PERIODS])
n = len(data); y0, y1 = data.year.min(), data.year.max()
print(f"GDP: {gdp_all.year.min()}–{gdp_all.year.max()} ({len(gdp_all)} năm) | Lạm phát: {inf.year.min()}–{inf.year.max()} | Dùng chung: {n} năm")

EVENTS = {1986: "Đổi Mới", 1997: "Khủng hoảng\ntài chính châu Á", 2008: "Khủng hoảng\ntài chính toàn cầu",
          2011: "Nghị quyết 11\n(kiềm chế lạm phát)", 2020: "COVID-19"}

def save(fig, name):
    fig.savefig(name, dpi=200, bbox_inches="tight", facecolor="white"); plt.show()

# %% Hình 1. Dòng thời gian hai chuỗi và các cú sốc
fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 8.6), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": .08})
a1.fill_between(gdp_all.year, gdp_all.gdp, color=C_G, alpha=.18); a1.plot(gdp_all.year, gdp_all.gdp, "-o", color=C_G, lw=2.6, ms=6, mec="white")
a1.axhline(gdp_all.gdp.mean(), color=C_G, ls="--", lw=1.2); a1.text(1.006, gdp_all.gdp.mean(), f"TB\n{gdp_all.gdp.mean():.1f}%", transform=a1.get_yaxis_transform(), color=C_G, fontsize=9.5, va="center")
a1.grid(False, axis="x"); a2.grid(False, axis="x"); a1.set_ylabel("Tăng trưởng GDP (%/năm)", color=C_G); a1.set_title("Tăng trưởng GDP và lạm phát của Việt Nam qua các cú sốc lớn", loc="left", pad=34)
a2.fill_between(inf.year, inf.inflation, color=C_I, alpha=.18); a2.plot(inf.year, inf.inflation, "-o", color=C_I, lw=2.6, ms=6, mec="white")
a2.axhline(inf.inflation.mean(), color=C_I, ls="--", lw=1.2); a2.text(1.006, inf.inflation.mean(), f"TB\n{inf.inflation.mean():.1f}%", transform=a2.get_yaxis_transform(), color=C_I, fontsize=9.5, va="center")
a2.set_ylabel("Lạm phát (%/năm)", color=C_I); a2.set_xlabel("Năm")
for k, (s, e, lab) in enumerate(PERIODS):                                     # dải màu theo giai đoạn
    if k % 2 == 0:
        for a in (a1, a2): a.axvspan(s - .5, e + .5, color="#eef1f8", zorder=0, lw=0)
    a1.text((s + e) / 2, .03, lab, transform=a1.get_xaxis_transform(), ha="center", fontsize=10, color="#556", fontweight="bold")
for yr, lab in EVENTS.items():
    if gdp_all.year.min() <= yr <= gdp_all.year.max():
        for a in (a1, a2): a.axvline(yr, color="#333", ls=":", lw=1.2, alpha=.8)
        ha = {2008: "right", 2011: "left"}.get(yr, "center"); dx = {2008: -.25, 2011: .25}.get(yr, 0)
        a1.text(yr + dx, 1.03, lab, transform=a1.get_xaxis_transform(), ha=ha, va="bottom", fontsize=9, color="#222")
imax = inf.loc[inf.inflation.idxmax()]; imin = inf.loc[inf.inflation.idxmin()]
a2.annotate(f"Đỉnh lạm phát\n{imax.year:.0f}: {imax.inflation:.1f}%", (imax.year, imax.inflation), (imax.year + 3.5, imax.inflation - 2),
            arrowprops=dict(arrowstyle="->", color=C_I), color=C_I, fontweight="bold", fontsize=10)
if imin.inflation < 1:
    a2.annotate(f"{imin.year:.0f}: {imin.inflation:.1f}%", (imin.year, imin.inflation), (imin.year + 2.5, imin.inflation - .8), arrowprops=dict(arrowstyle="->", color=C_I), color=C_I, fontsize=10)
gmin = gdp_all.loc[gdp_all[gdp_all.year >= 2000].gdp.idxmin()]
a1.annotate(f"Thấp nhất từ 2000\n{gmin.year:.0f}: {gmin.gdp:.1f}%", (gmin.year, gmin.gdp), (gmin.year - 9, gmin.gdp + .6), arrowprops=dict(arrowstyle="->", color=C_G), color=C_G, fontweight="bold", fontsize=10)
a2.set_xlim(gdp_all.year.min() - .7, gdp_all.year.max() + .7)
save(fig, "hinh_ch5_1_dong_thoi_gian.png")

# %% Hình 2. Quan hệ tăng trưởng - lạm phát và phân loại 4 góc phần tư
mg, mi = data.gdp.median(), data.inflation.median()
r, p = stats.pearsonr(data.gdp, data.inflation); rho, prho = stats.spearmanr(data.gdp, data.inflation)
fig, ax = plt.subplots(figsize=(11.5, 8))
xl, yl = (data.gdp.min() - .6, data.gdp.max() + .8), (data.inflation.min() - 2, data.inflation.max() + 3)
ax.fill_between([mg, xl[1]], mi, yl[0], color="#2a9d8f", alpha=.07); ax.fill_between([xl[0], mg], mi, yl[1], color="#d62828", alpha=.07)
ax.fill_between([mg, xl[1]], mi, yl[1], color="#f4a261", alpha=.07); ax.fill_between([xl[0], mg], mi, yl[0], color="#6c8ebf", alpha=.07)
sns.regplot(data=data, x="gdp", y="inflation", scatter=False, color="#444", line_kws=dict(lw=2, ls="--"), ci=90, ax=ax)
sns.scatterplot(data=data, x="gdp", y="inflation", hue="period", palette=PCOL, s=170, edgecolor="white", linewidth=1.6, ax=ax, zorder=5)
ax.axvline(mg, color="gray", lw=1); ax.axhline(mi, color="gray", lw=1)
for q, (xx, yy, ha, va, t, c) in enumerate([(xl[1] - .05, yl[0] + .3, "right", "bottom", "Tăng trưởng cao – lạm phát thấp\n(vùng ổn định)", "#1b7f72"),
                                           (xl[1] - .05, yl[1] - .3, "right", "top", "Tăng trưởng cao – lạm phát cao\n(nóng)", "#c77700"),
                                           (xl[0] + .05, yl[1] - .3, "left", "top", "Tăng trưởng thấp – lạm phát cao\n(đình lạm / sốc)", "#b3261e"),
                                           (xl[0] + .05, yl[0] + .3, "left", "bottom", "Tăng trưởng thấp – lạm phát thấp\n(cầu yếu)", "#46689a")]):
    ax.text(xx, yy, t, ha=ha, va=va, fontsize=10.5, color=c, fontweight="bold")
dev = ((data.inflation - mi).abs() / data.inflation.std() + (data.gdp - mg).abs() / data.gdp.std())
for _, row in data.loc[dev.nlargest(7).index].iterrows():                      # gắn nhãn 7 năm nổi bật nhất
    ax.annotate(f"{row.year:.0f}", (row.gdp, row.inflation), (6, 7), textcoords="offset points", fontsize=11, fontweight="bold")
ax.set(xlim=xl, ylim=yl, xlabel="Tăng trưởng GDP (%)", ylabel="Lạm phát (%)")
ax.set_title(f"Lạm phát và tăng trưởng, {y0}–{y1}", loc="left", pad=26)
ax.text(0, 1.015, f"Pearson r = {r:.2f} (p = {p:.2f})  ·  Spearman ρ = {rho:.2f} (p = {prho:.2f})  ·  nét đứt: hồi quy ± KTC 90%  ·  vạch xám: trung vị",
        transform=ax.transAxes, fontsize=9, color="#555")
ax.grid(False); ax.legend(title="Giai đoạn", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
save(fig, "hinh_ch5_2_quan_he.png")

# %% Hình 3. Độ trễ và tương quan trượt
lags = np.arange(-4, 5); cc = []
for k in lags:
    s = pd.concat([data.inflation, data.gdp.shift(-k)], axis=1).dropna()
    cc.append(stats.pearsonr(s.iloc[:, 0], s.iloc[:, 1])[0])
cc = np.array(cc); ci = 1.96 / np.sqrt(n)
win = 7; roll = data.set_index("year").gdp.rolling(win).corr(data.set_index("year").inflation).dropna()
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.15], "wspace": .22})
cols = [C_I if abs(c) > ci else "#b8bfd0" for c in cc]
a.bar(lags, cc, color=cols, edgecolor="white"); a.axhspan(-ci, ci, color="gray", alpha=.15, label="vùng không có ý nghĩa (±1,96/√n)")
a.axhline(0, color="k", lw=.8); a.set_xticks(lags)
a.set(xlabel="Độ trễ k (năm): lạm phát năm t  với  GDP năm t + k", ylabel="Hệ số tương quan", title="Tương quan chéo: ai đi trước?")
for x, c in zip(lags, cc): a.text(x, c + (.025 if c >= 0 else -.025), f"{c:.2f}", ha="center", va="bottom" if c >= 0 else "top", fontsize=9)
a.legend(fontsize=9, loc="lower left")
b.fill_between(roll.index, roll, 0, where=roll >= 0, color="#2a9d8f", alpha=.35); b.fill_between(roll.index, roll, 0, where=roll < 0, color="#d62828", alpha=.35)
b.plot(roll.index, roll, color="#222", lw=2.2); b.axhline(0, color="k", lw=.8); b.set_ylim(-1, 1)
b.set(xlabel=f"Năm kết thúc cửa sổ {win} năm", ylabel="Tương quan trượt", title=f"Quan hệ thay đổi theo thời gian (cửa sổ {win} năm)")
fig.suptitle("Lạm phát và tăng trưởng: độ trễ và tính ổn định của quan hệ", fontsize=16, fontweight="bold", y=1.03)
save(fig, "hinh_ch5_3_do_tre.png")

# %% Hình 4. Phân phối theo giai đoạn
fig, axs = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"wspace": .2})
for a, col, lab, c in zip(axs, ["gdp", "inflation"], ["Tăng trưởng GDP (%)", "Lạm phát (%)"], [C_G, C_I]):
    sns.boxplot(data=data, x="period", y=col, color=c, width=.5, fliersize=0, boxprops=dict(alpha=.25), linewidth=1.6, ax=a)
    sns.stripplot(data=data, x="period", y=col, hue="period", palette=PCOL, size=10, edgecolor="white", linewidth=1.2, legend=False, ax=a, jitter=.12)
    med = data.groupby("period", observed=True)[col].median()
    for i, (pn, v) in enumerate(med.items()): a.text(i + .3, v, f"{v:.1f}", fontsize=10, fontweight="bold", va="center", color=c)
    for _, row in data.loc[[data[col].idxmax(), data[col].idxmin()]].iterrows():
        a.annotate(f"{row.year:.0f}", (list(PCOL).index(row.period), row[col]), (10, 4), textcoords="offset points", fontsize=10, fontweight="bold")
    a.set(xlabel="", ylabel=lab, title=("Tăng trưởng GDP" if col == "gdp" else "Lạm phát") + " theo giai đoạn (số = trung vị)")
fig.suptitle("Mỗi giai đoạn một bức tranh khác nhau", fontsize=16, fontweight="bold", y=1.02)
save(fig, "hinh_ch5_4_giai_doan.png")

# %% Hình 5. Bản đồ nhiệt từng năm (z-score)
z = data.set_index("year")[["gdp", "inflation"]].apply(lambda s: (s - s.mean()) / s.std()).T
lab = data.set_index("year")[["gdp", "inflation"]].T.round(1)
fig, ax = plt.subplots(figsize=(15, 3.6))
sns.heatmap(z, cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5, annot=lab, fmt="", annot_kws={"size": 9}, linewidths=1.5, linecolor="white",
            cbar_kws={"label": "độ lệch so với trung bình (số độ lệch chuẩn)", "shrink": .9, "aspect": 12}, ax=ax)
ax.set_yticklabels(["Tăng trưởng GDP (%)", "Lạm phát (%)"], rotation=0); ax.set_xticklabels([f"{int(t)}" for t in z.columns], rotation=90); ax.set_xlabel("")
ax.set_title("Năm nào cao, năm nào thấp hơn trung bình? (đỏ = cao hơn, xanh = thấp hơn trung bình)", loc="left", pad=10)
save(fig, "hinh_ch5_5_ban_do_nhiet.png")

# %% Nhận xét tự động (toàn bộ số liệu tính từ dữ liệu)
ex = data[(data.inflation - data.inflation.mean()).abs() <= 2 * data.inflation.std()]
r_ex, p_ex = stats.pearsonr(ex.gdp, ex.inflation); drop = sorted(set(data.year) - set(ex.year))
best = lags[np.argmax(np.abs(cc))]
shock = data[(data.inflation >= data.inflation.quantile(.75)) & (data.gdp <= data.gdp.median())].year.tolist()
tbl = data.groupby("period", observed=True).agg(gdp_tb=("gdp", "mean"), lam_phat_tb=("inflation", "mean"), lam_phat_max=("inflation", "max")).round(2)
print("\n===== NHẬN XÉT TỰ ĐỘNG =====")
print(tbl)
print(f"\n1) Tương quan chung GDP–lạm phát: Pearson r = {r:.2f} (p = {p:.2f}), Spearman ρ = {rho:.2f} -> "
      f"{'có ý nghĩa thống kê' if p < .05 else 'chưa đủ bằng chứng về quan hệ tuyến tính ổn định'}.")
if drop: print(f"2) Bỏ năm ngoại lai lạm phát {drop}: r = {r_ex:.2f} (p = {p_ex:.2f}) -> kết quả {'khác nhiều' if abs(r_ex - r) > .15 else 'tương đối bền vững'} so với toàn mẫu.")
print(f"3) Độ trễ mạnh nhất: k = {best:+d} năm (r = {cc[list(lags).index(best)]:.2f}); ngưỡng ý nghĩa ±{ci:.2f}.")
print(f"4) Tương quan trượt {win} năm dao động từ {roll.min():.2f} đến {roll.max():.2f} -> quan hệ {'không ổn định theo thời gian' if roll.max() - roll.min() > .8 else 'khá ổn định'}.")
print(f"5) Năm lạm phát thuộc nhóm cao nhất (25% trên) mà tăng trưởng ≤ trung vị: {shock}")
print(f"6) Lạm phát đỉnh {imax.year:.0f} = {imax.inflation:.1f}%; tăng trưởng thấp nhất từ 2000: {gmin.year:.0f} = {gmin.gdp:.1f}%.")
