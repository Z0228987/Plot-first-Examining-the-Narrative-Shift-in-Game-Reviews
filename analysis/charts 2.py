import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- 配置 ----------
csv_path = r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\dim_trends\dim_year_shares.csv"     # 你的占比数据
out_dir = Path("fig_periods")         # 输出文件夹
out_dir.mkdir(exist_ok=True, parents=True)

# 分段（可按需要微调边界）
periods = {
    "1981–1985_Early_8bit": (1981, 1985),
    "1986–1991_16bit_Transition": (1986, 1991),
    "1992–1997_3D_CD_ROM": (1992, 1997),
    "1998–2006_2000s_Consolidation": (1998, 2006),
}

# 需要绘制的维度（与 CSV 列名一致）
dims = ["narrative", "technical", "aesthetic", "playability", "affective"]

# ---------- 读数据 ----------
df = pd.read_csv(csv_path)
# 只保留需要的列，确保按年份排序
cols_needed = ["year"] + dims
df = df[cols_needed].sort_values("year")

# ---------- 逐段绘图 ----------
for title, (start, end) in periods.items():
    sub = df[(df["year"] >= start) & (df["year"] <= end)].copy()
    if sub.empty:
        print(f"[WARN] {title} 范围内没有数据（{start}-{end}）。")
        continue

    plt.figure(figsize=(9, 5))
    for d in dims:
        plt.plot(sub["year"], sub[d], label=d)  # 不指定颜色，matplotlib 默认配色

    plt.title(f"Dimension Shares {start}–{end}")
    plt.xlabel("Year")
    plt.ylabel("Share")
    plt.ylim(0, max(0.42, sub[dims].max().max() * 1.1))  # 留一点顶部空间
    plt.legend(loc="best", ncol=1, frameon=True)
    plt.grid(alpha=0.25, linestyle="--")

    out_file = out_dir / f"dim_shares_{start}_{end}.png"
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"[OK] Saved: {out_file}")

# ---------- （可选）统一风格备注 ----------
# 如果想让四张图的 y 轴范围完全一致，便于对比，可固定 y 上限：
# 替换上面的 plt.ylim(...) 为： plt.ylim(0, 0.42)
