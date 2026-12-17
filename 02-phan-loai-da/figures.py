"""Generate the comparison and per-model figures from validated test predictions."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#18569a"
DARK = "#193451"


def heatmap(file, title, values, columns, names):
    fig, ax = plt.subplots(figsize=(max(10, len(columns)*1.3), 7))
    ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=9)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.2f}", color="white" if value >= 62 else DARK, ha="center", va="center")
    ax.set_title(title, fontsize=15, color=DARK, pad=19)
    fig.tight_layout()
    fig.savefig(file, dpi=125)
    plt.close(fig)


def render_figures(dest, models, plots, labels, fields):
    names = [m["model"] for m in models]
    short = ["Acc.", "Macro-F1", "Precision", "Recall", "Specificity", "F1 (w)", "ROC-AUC", "PR-AUC", "AP"]
    values = [[m[f"{key}_{c}_percent"] for key in fields for c in plots] for m in models]
    heatmap(dest / "comparison.png", "HAM10000   /   Kết quả kiểm thử (%)   ·   Tỷ lệ đóng băng backbone 0% và 80%",
            values, [f"{key}\n{ratio}%" for key in short for ratio in [0, 80]], names)
    for c, data in plots.items():
        ratio = 0 if c == "before" else 80
        title = f"HAM10000   /   Đóng băng {ratio}% backbone"
        heatmap(dest / f"{c}_per_class_metrics.png", f"{title}   ·   F1 từng lớp (%)",
                [data[n]["f1"] * 100 for n in names], labels, names)
        for key, filename, heading in [
            ("history", "learning_curves", "Macro-F1 trên tập xác thực theo epoch"),
            ("matrix", "confusion_matrices", "Ma trận nhầm lẫn · Hàng thật, cột dự đoán"),
            ("roc", "roc_curves", "ROC · Tỷ lệ dương tính giả và tỷ lệ dương tính thật"),
            ("pr", "precision_recall_curves", "Recall và Precision theo lớp"),
        ]:
            fig, axes = plt.subplots(4, 4, figsize=(17, 13))
            axes = list(axes.flat)
            for ax, name in zip(axes, names):
                obj = data[name][key]
                ax.set_title(name, color=DARK, fontsize=12, weight="bold")
                ax.tick_params(labelsize=9)
                if key == "history":
                    best = int(np.argmax(obj))
                    ax.plot(range(1, len(obj)+1), np.array(obj)*100, color=BLUE)
                    ax.scatter(best+1, obj[best]*100, color="#ae421b", zorder=3)
                    ax.set(xlim=(0,31), ylim=(0,82), xticks=[1,5,10,15,20,25,30])
                    ax.grid(alpha=.16)
                elif key == "matrix":
                    fractions = obj / obj.sum(axis=1)[:, None]
                    ax.imshow(fractions, aspect="auto", cmap="Blues", vmin=0, vmax=1)
                    ax.set_xticks(range(7), labels)
                    ax.set_yticks(range(7), labels)
                    for (i, j), n in np.ndenumerate(obj):
                        ax.text(j, i, str(n), ha="center", va="center", fontsize=9,
                                color="white" if fractions[i,j] > .6 else DARK)
                else:
                    for (x, y), label in zip(obj, labels):
                        ax.plot(x, y, lw=1.2, label=label)
                    if key == "roc":
                        ax.plot([0,1],[0,1], "--", color="gray", lw=.8)
                    ax.set(xlim=(-.01,1.01), ylim=(-.01,1.01))
                    ax.grid(alpha=.16)
            for ax in axes[len(names):]:
                ax.axis("off")
            if key in ("roc", "pr"):
                fig.legend(*axes[0].get_legend_handles_labels(), loc="center",
                           bbox_to_anchor=(.58,.14), ncol=4, frameon=False, fontsize=13)
            elif key == "history":
                fig.text(.36,.14,"Điểm đỏ đánh dấu epoch được chọn theo Macro-F1 xác thực cao nhất (%)", color=DARK, fontsize=13)
            fig.suptitle(f"{title}   ·   {heading}", color=DARK, fontsize=17)
            fig.tight_layout(pad=1.6)
            fig.savefig(dest / f"{c}_{filename}.png", dpi=115)
            plt.close(fig)
