import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.gridspec import GridSpec
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection

# ============================== THAM SỐ ======================================
SEED   = 7
L      = 5.0      # nửa cạnh hộp: hộp là [-L, L]^3
NB     = 3        # số hạt bụi
NG     = 4000     # số phân tử khí (mô phỏng)
NG_DRAW = 1100    # số phân tử khí được VẼ (để video nhẹ, không ảnh hưởng vật lý)
R      = 0.60     # bán kính hạt bụi
M      = 5.0      # khối lượng hạt bụi (phân tử khí có khối lượng 1, kT = 1)
DT     = 0.02     # bước thời gian vật lý
SUB    = 12       # số bước vật lý trong 1 khung hình
FRAMES = 540      # 540 khung / 30 fps = 18 giây
FPS    = 30
TAIL   = 320      # độ dài vệt đường đi (số khung hình)
COLORS = ["#00e5ff", "#ff4d8d", "#ffc531"]       # cyan, hồng, vàng
BG, PANEL, GRID, TXT = "#070b14", "#0e1424", "#2a3350", "#cfd8ee"


# ============================== LÕI VẬT LÝ ===================================
def simulate(nb, frames, ng=NG, r=R, m_big=M, seed=SEED, record_gas=True,
             start=None):
    """Mô phỏng va chạm phân tử - hạt bụi. Trả về dict kết quả."""
    rng = np.random.default_rng(seed)
    gp = rng.uniform(-L, L, (ng, 3))                 # vị trí phân tử khí
    gv = rng.normal(0.0, 1.0, (ng, 3))               # vận tốc ~ Maxwell (kT=m=1)
    if start is None:
        bp = rng.uniform(-(L - 1.5), L - 1.5, (nb, 3))
    else:
        bp = np.array(start, float)
    bv = rng.normal(0.0, np.sqrt(1.0 / m_big), (nb, 3))   # cân bằng nhiệt
    lim = L - r                                           # tâm hạt bụi ∈ [-lim, lim]
    k_big, k_gas = 2 * m_big / (m_big + 1), 2 / (m_big + 1)

    traj = np.empty((frames, nb, 3)); traj[0] = bp
    ncoll = np.zeros((frames, nb), int)                   # số va chạm tích lũy
    gas = np.empty((frames, NG_DRAW, 3), np.float32) if record_gas else None
    flash = [None] * frames                               # vị trí phân tử vừa va chạm
    if record_gas:
        gas[0] = gp[:NG_DRAW]

    for f in range(1, frames):
        hits_f, cnt = [], np.zeros(nb, int)
        for _ in range(SUB):
            gp += gv * DT
            bp += bv * DT
            # phản xạ phân tử khí ở 6 thành hộp
            for ax in range(3):
                hi = gp[:, ax] > L;  gp[hi, ax] = 2 * L - gp[hi, ax];  gv[hi, ax] *= -1
                lo = gp[:, ax] < -L; gp[lo, ax] = -2 * L - gp[lo, ax]; gv[lo, ax] *= -1
            # phản xạ hạt bụi (tính cả bán kính) -> luôn nằm trong hộp
            hi = bp > lim;  bp[hi] = 2 * lim - bp[hi];  bv[hi] *= -1
            lo = bp < -lim; bp[lo] = -2 * lim - bp[lo]; bv[lo] *= -1
            # va chạm đàn hồi phân tử - hạt bụi
            for p in range(nb):
                d = gp - bp[p]
                r2 = np.einsum("ij,ij->i", d, d)
                hit = np.flatnonzero(r2 < r * r)
                if hit.size:
                    n = d[hit] / np.sqrt(r2[hit])[:, None]
                    vn = np.einsum("ij,ij->i", gv[hit] - bv[p], n)
                    ok = vn < 0                                  # chỉ xử lý khi đang lao vào nhau
                    hit, n, vn = hit[ok], n[ok], vn[ok]
                    if hit.size:
                        gv[hit] -= k_big * vn[:, None] * n
                        bv[p]   += (k_gas * vn[:, None] * n).sum(0)
                        gp[hit]  = bp[p] + n * r * 1.001
                        cnt[p]  += hit.size
                        if record_gas:
                            hits_f.append(gp[hit].copy())
        traj[f] = bp
        ncoll[f] = ncoll[f - 1] + cnt
        if record_gas:
            gas[f] = gp[:NG_DRAW]
            flash[f] = np.vstack(hits_f).astype(np.float32) if hits_f else np.empty((0, 3), np.float32)
    if record_gas:
        flash[0] = np.empty((0, 3), np.float32)
    return dict(traj=traj, gas=gas, flash=flash, ncoll=ncoll)


# ============================== VIDEO ========================================
def _style3d(ax):
    ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.05, 0.08, 0.14, 0.55))
        a.pane.set_edgecolor(GRID)
        a._axinfo["grid"]["color"] = (0.35, 0.42, 0.62, 0.22)
        a._axinfo["grid"]["linewidth"] = 0.6
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_zlim(-L, L)
    ax.set_box_aspect((1, 1, 1))
    ticks = [-L, 0, L]
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)   # <-- hiện đủ trục X, Y, Z
    ax.tick_params(colors="#8d99b8", labelsize=8, pad=-2)
    ax.zaxis.set_tick_params(pad=2)
    ax.set_xlabel("X", color="#ff8a80", fontsize=14, fontweight="bold", labelpad=4)
    ax.set_ylabel("Y", color="#9ccc65", fontsize=14, fontweight="bold", labelpad=4)
    ax.set_zlabel("Z", color="#82b1ff", fontsize=14, fontweight="bold", labelpad=6)  # <-- nhãn trục Z
    # khung hộp (12 cạnh)
    c = np.array([[x, y, z] for x in (-L, L) for y in (-L, L) for z in (-L, L)])
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(c[i] != c[j]) == 1:
                ax.plot(*zip(c[i], c[j]), color="#6f7fb3", lw=1.0, alpha=0.65)


def make_video(sim, path="brown3d.mp4", dpi=100):
    traj, gas, flash, ncoll = sim["traj"], sim["gas"], sim["flash"], sim["ncoll"]
    frames = len(traj)
    assert np.abs(traj).max() <= L, "Hạt bụi ra khỏi hộp!"
    msd = ((traj - traj[0]) ** 2).sum(2)                         # (frames, nb)
    cols = [to_rgb(c) for c in COLORS]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[2.35, 1, 1], left=0.005, right=0.985,
                  top=0.865, bottom=0.075, wspace=0.28, hspace=0.34)
    # khung 3D nằm trên bảng tọa độ để không che các nhãn trục X, Y, Z
    gs3 = GridSpec(1, 1, figure=fig, left=0.005, right=0.55, top=0.885, bottom=0.215)
    ax3 = fig.add_subplot(gs3[0, 0], projection="3d")
    _style3d(ax3)

    # --- các hình chiếu 2D và đồ thị MSD
    planes = [(0, 1, "Hình chiếu xy", "x", "y", gs[0, 1]),
              (1, 2, "Hình chiếu yz", "y", "z", gs[0, 2]),
              (0, 2, "Hình chiếu xz", "x", "z", gs[1, 1])]
    ax2 = []
    for i, j, ttl, lx, ly, spec in planes:
        a = fig.add_subplot(spec); a.set_facecolor(PANEL)
        a.set_xlim(-L, L); a.set_ylim(-L, L); a.set_aspect("equal")
        a.set_title(ttl, color=TXT, fontsize=10, pad=4)
        a.set_xlabel(lx, color="#8d99b8", fontsize=9, labelpad=0)
        a.set_ylabel(ly, color="#8d99b8", fontsize=9, labelpad=0)
        a.set_xticks([-L, 0, L]); a.set_yticks([-L, 0, L])
        a.tick_params(colors="#8d99b8", labelsize=7, length=2)
        a.grid(True, color=GRID, lw=0.5, ls=":")
        for s in a.spines.values(): s.set_color(GRID)
        ax2.append(a)
    am = fig.add_subplot(gs[1, 2]); am.set_facecolor(PANEL)
    am.set_xlim(0, frames); am.set_ylim(0, msd.max() * 1.08)
    am.set_title("Độ dời bình phương |r(t) - r(0)|²", color=TXT, fontsize=10, pad=4)
    am.set_xlabel("khung hình (thời gian)", color="#8d99b8", fontsize=9, labelpad=0)
    am.tick_params(colors="#8d99b8", labelsize=7, length=2)
    am.grid(True, color=GRID, lw=0.5, ls=":")
    for s in am.spines.values(): s.set_color(GRID)
    msd_lines = [am.plot([], [], color=COLORS[p], lw=1.2, alpha=0.9)[0] for p in range(NB)]
    msd_avg, = am.plot([], [], color="white", lw=2.0, label="trung bình")
    am.legend(loc="upper left", fontsize=7, facecolor=PANEL, edgecolor=GRID, labelcolor=TXT)

    # --- phân tử khí + phân tử vừa va chạm (lóe sáng) + vệt + đầu hạt bụi
    gas_art, = ax3.plot([], [], [], ls="none", marker=".", ms=2.2, color="#7d93d6", alpha=0.35)
    flash_art, = ax3.plot([], [], [], ls="none", marker="o", ms=3.2, color="#ffffff", alpha=0.95)
    lc3 = [Line3DCollection([np.zeros((2, 3))]) for _ in range(NB)]
    for c in lc3: ax3.add_collection3d(c)
    glow = []                                            # 3 lớp tạo hiệu ứng phát sáng
    for p in range(NB):
        glow.append([ax3.plot([], [], [], "o", ms=ms, color=COLORS[p], alpha=al,
                              markeredgewidth=0)[0]
                     for ms, al in ((34, 0.10), (22, 0.22), (11, 1.0))])
    shadow = [ax3.plot([], [], [], "o", ms=7, color=COLORS[p], alpha=0.25, markeredgewidth=0)[0]
              for p in range(NB)]                        # bóng chiếu xuống mặt đáy
    lc2 = [[LineCollection([], linewidths=1.6) for _ in range(NB)] for _ in planes]
    head2 = []
    for k, (i, j, *_r) in enumerate(planes):
        for p in range(NB): ax2[k].add_collection(lc2[k][p])
        head2.append([ax2[k].plot([], [], "o", ms=6, color=COLORS[p], mec="white", mew=0.6)[0]
                      for p in range(NB)])

    # --- tiêu đề + bảng tọa độ (cột X, Y, Z)
    fig.text(0.02, 0.945, "CHUYỂN ĐỘNG BROWN 3D", color="white", fontsize=19, fontweight="bold", va="center")
    fig.text(0.02, 0.905, "Hạt bụi bị hàng nghìn phân tử khí va đập · va chạm đàn hồi · phản xạ ở thành hộp",
             color="#8d99b8", fontsize=10, va="center")
    clock = fig.text(0.985, 0.945, "", color="#cfd8ee", fontsize=11, ha="right", va="center", family="DejaVu Sans Mono")
    bx, by = 0.030, 0.035
    fig.patches.append(plt.Rectangle((bx - 0.012, by - 0.02), 0.465, 0.19, transform=fig.transFigure,
                                     facecolor="#0b1020", edgecolor=GRID, lw=0.8, zorder=1))
    hdr = "Hạt      X        Y        Z      Va chạm"
    fig.text(bx + 0.022, by + 0.135, hdr, color="#8d99b8", fontsize=10, family="DejaVu Sans Mono", zorder=6)
    rows = []
    for p in range(NB):
        yy = by + 0.098 - p * 0.042
        fig.text(bx, yy, "●", color=COLORS[p], fontsize=13, va="center", zorder=6)
        rows.append(fig.text(bx + 0.022, yy, "", color=COLORS[p], fontsize=10.5, va="center",
                             family="DejaVu Sans Mono", zorder=6))

    def update(f):
        lo = max(0, f - TAIL)
        for p in range(NB):
            pts = traj[lo:f + 1, p]
            if len(pts) > 1:
                segs = np.stack([pts[:-1], pts[1:]], axis=1)
                a = np.linspace(0.0, 1.0, len(segs)) ** 1.6                 # vệt mờ dần về đuôi
                rgba = np.column_stack([np.tile(cols[p], (len(segs), 1)), 0.08 + 0.92 * a])
                lc3[p].set_segments(segs); lc3[p].set_color(rgba)
                lc3[p].set_linewidth(0.6 + 2.2 * a)
                for k, (i, j, *_r) in enumerate(planes):
                    lc2[k][p].set_segments(segs[:, :, [i, j]]); lc2[k][p].set_color(rgba)
                    lc2[k][p].set_linewidth(0.5 + 1.6 * a)
            x, y, z = traj[f, p]
            for g in glow[p]: g.set_data_3d([x], [y], [z])
            shadow[p].set_data_3d([x], [y], [-L])          # bóng trên mặt đáy z = -L
            for k, (i, j, *_r) in enumerate(planes):
                head2[k][p].set_data([traj[f, p, i]], [traj[f, p, j]])
            rows[p].set_text(f"{p + 1}   {x:+7.2f}  {y:+7.2f}  {z:+7.2f}   {ncoll[f, p]:6d}")
        gp = gas[f]
        gas_art.set_data_3d(gp[:, 0], gp[:, 1], gp[:, 2])
        fl = np.vstack([flash[q] for q in range(max(0, f - 1), f + 1)])
        flash_art.set_data_3d(fl[:, 0], fl[:, 1], fl[:, 2])
        ax3.view_init(elev=20 + 6 * np.sin(f / 140), azim=-58 + 0.22 * f)  # camera xoay chậm
        for p in range(NB): msd_lines[p].set_data(np.arange(f + 1), msd[:f + 1, p])
        msd_avg.set_data(np.arange(f + 1), msd[:f + 1].mean(1))
        clock.set_text(f"t = {f * SUB * DT:6.1f}   khung {f + 1:3d}/{frames}")
        return []

    ani = FuncAnimation(fig, update, frames=frames, interval=1000 / FPS, blit=False)
    ani.save(path, writer=FFMpegWriter(fps=FPS, bitrate=6000, codec="libx264",
                                       extra_args=["-pix_fmt", "yuv420p", "-preset", "medium"]),
             dpi=dpi, savefig_kwargs={"facecolor": BG})
    plt.close(fig)
    print("Đã lưu video:", path)


# ============================== KIỂM CHỨNG MSD ===============================
def msd_check(path="msd_kiem_chung.png", nb=24, frames=700):
    """Kiểm chứng: MSD theo độ trễ τ. Ngắn hạn ~ τ² (chuyển động đạn đạo),
    trung hạn ~ τ (khuếch tán, MSD = 6Dτ), dài hạn bão hòa vì hộp có kích thước hữu hạn."""
    res = simulate(nb, frames, record_gas=False, seed=11)
    tr = res["traj"]
    lags = np.unique(np.round(np.logspace(0, np.log10(frames - 50), 40)).astype(int))
    msd = np.array([((tr[l:] - tr[:-l]) ** 2).sum(2).mean() for l in lags])
    tau = lags * SUB * DT
    kT_over_M = 1.0 / M
    ball = 3 * kT_over_M * tau ** 2                         # đạn đạo: <r²> = 3 kT/M · τ²
    mid = (tau > 8) & (tau < 40)                            # vùng khuếch tán
    D = np.polyfit(tau[mid], msd[mid], 1)[0] / 6
    fig, ax = plt.subplots(figsize=(8, 5.2), facecolor="white")
    ax.loglog(tau, msd, "o-", color="#d81b60", label="Mô phỏng (24 hạt bụi)")
    ax.loglog(tau, ball, "--", color="#1e88e5", label=r"Đạn đạo: $3k_BT\,\tau^2/M$")
    ax.loglog(tau, 6 * D * tau, "--", color="#43a047", label=rf"Khuếch tán: $6D\tau$,  $D\approx{D:.2f}$")
    ax.set_xlabel(r"độ trễ $\tau$ (đơn vị thời gian mô phỏng)"); ax.set_ylabel(r"MSD $\langle |\Delta r|^2\rangle$")
    ax.set_title("Kiểm chứng chuyển động Brown: ba chế độ của MSD"); ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    print(f"Đã lưu {path}; hệ số khuếch tán ước lượng D ≈ {D:.3f}")


# ============================== CHẠY =========================================
if __name__ == "__main__":
    sim = simulate(NB, FRAMES)
    print("Tổng va chạm vào từng hạt bụi:", sim["ncoll"][-1])
    make_video(sim, "brown3d.mp4")
    msd_check()
    # Colab: from google.colab import files; files.download('brown3d.mp4')
