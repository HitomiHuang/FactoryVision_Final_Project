"""Generate stage3_report.pdf from results/*.json and results/vis, results/failure images."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image


STAGE3_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = STAGE3_DIR / "results"
OUT_PDF = STAGE3_DIR / "stage3_report.pdf"

matplotlib.rcParams["font.family"] = "Microsoft JhengHei"
matplotlib.rcParams["axes.unicode_minus"] = False


# ── helpers ──────────────────────────────────────────────────────────────────

def load_img(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _style_header(tbl):
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c5f9e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eef2f8")


def _f1(tp, fp, fn):
    """Compute F1 directly from TP/FP/FN counts."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def _best_f1_conf(sweep):
    """Return (best_f1, best_conf) from threshold sweep, using argmax — no hardcoding."""
    best_f1, best_conf = max(
        ((_f1(s["tp"], s["fp"], s["fn"]), s["conf_threshold"]) for s in sweep),
        key=lambda x: x[0]
    )
    return best_f1, best_conf


# ── page 1: title ─────────────────────────────────────────────────────────────

def title_page(pdf, d1, extra, map_cmp):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    ax.text(0.5, 0.88, "Stage 3 Object Detection Report",
            ha="center", va="center", fontsize=22, fontweight="bold",
            transform=ax.transAxes)
    ax.text(0.5, 0.82, "FactoryVision Final Project — Team05",
            ha="center", va="center", fontsize=14, color="#444444",
            transform=ax.transAxes)
    ax.text(0.5, 0.77, "實驗編號：D1　　偵測器：YOLOv8n",
            ha="center", va="center", fontsize=12, color="#222222",
            transform=ax.transAxes)

    ax.plot([0.08, 0.92], [0.74, 0.74], color="#aaaaaa", linewidth=0.8,
            transform=ax.transAxes, clip_on=False)

    s = d1["settings"]
    rows = [
        ("偵測器", s["model_name"]),
        ("Pretrained", "COCO（Ultralytics 公開權重）"),
        ("Input size", f"{s['input_size']} x {s['input_size']} px"),
        ("Training epochs", str(s["epochs"])),
        ("Training batch size", "16"),
        ("Inference / val batch size", "1"),
        ("Learning rate", str(s["lr"])),
        ("Weight decay", str(s["weight_decay"])),
        ("Confidence threshold", f"{d1['conf_threshold']:.2f}"),
        ("NMS IoU threshold", f"{d1['nms_iou_threshold']:.2f}"),
        ("Random seed", str(s["seed"])),
    ]
    y0 = 0.69
    for label, value in rows:
        ax.text(0.26, y0, label, ha="right", fontsize=9.5, transform=ax.transAxes)
        ax.text(0.28, y0, value, ha="left", fontsize=9.5, transform=ax.transAxes)
        y0 -= 0.040

    ax.plot([0.08, 0.92], [y0 + 0.015, y0 + 0.015], color="#aaaaaa", linewidth=0.8,
            transform=ax.transAxes, clip_on=False)

    lat_mean = extra["latency"]["mean_ms"]
    lat_std  = extra["latency"]["std_ms"]
    lat_dev  = extra["latency"]["device"]
    m = d1["metrics"]
    results = [
        ("mAP@0.5 (Ultralytics low-conf val)", f"{map_cmp['conf_0001']['map50']:.4f}"),
        ("mAP@0.5 (conf=0.25 eval)", f"{m['map50']:.4f}"),
        ("mAP@0.5:0.95 (conf=0.25)", f"{d1['extra']['map50_95']:.4f}"),
        ("P @ common best-F1 point", f"{m['precision']:.4f}"),
        ("R @ common best-F1 point", f"{m['recall']:.4f}"),
        ("Parameters", f"{d1['params']:,}"),
        ("Checkpoint size", f"{d1['checkpoint_mb']:.2f} MB"),
        ("Latency mean+-std (3 runs)", f"{lat_mean:.3f} +- {lat_std:.3f} ms"),
        ("Best epoch (by val mAP@0.5)", str(d1.get("best_epoch", "—"))),
    ]
    for label, value in results:
        ax.text(0.26, y0, label, ha="right", fontsize=9.5, transform=ax.transAxes)
        ax.text(0.28, y0, value, ha="left", fontsize=9.5, fontweight="bold",
                transform=ax.transAxes)
        y0 -= 0.040

    ax.text(0.5, 0.03,
            f"裝置：{lat_dev}  |  數字來源：results/D1.json + results/extra_audit_data.json",
            ha="center", fontsize=8, color="#888888", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 2: results tables ────────────────────────────────────────────────────

def results_table_page(pdf, d1, extra, map_cmp):
    fig = plt.figure(figsize=(8.27, 11.69))

    # Table 1: overall
    ax = fig.add_axes([0.03, 0.72, 0.94, 0.22])
    ax.axis("off")
    ax.set_title("Table 1: D1 Official Results (評估設定見下方說明)",
                 fontsize=11, fontweight="bold", pad=10)
    col_labels = ["mAP@0.5\n(low-conf val)", "mAP@0.5\n(conf=0.25)", "mAP@0.5:0.95\n(conf=0.25)",
                  "P (best-F1\ncommon pt)", "R (best-F1\ncommon pt)", "Latency\n(mean ms)"]
    lat_mean = extra["latency"]["mean_ms"]
    m = d1["metrics"]
    cell_data = [[f"{map_cmp['conf_0001']['map50']:.4f}",
                  f"{m['map50']:.4f}",
                  f"{d1['extra']['map50_95']:.4f}",
                  f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                  f"{lat_mean:.2f}"]]
    tbl = ax.table(cellText=cell_data, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.5)
    _style_header(tbl)

    # Table 2: per-class P / R / AP50
    ax2 = fig.add_axes([0.03, 0.42, 0.94, 0.26])
    ax2.axis("off")
    ax2.set_title("Table 2: Per-class P / R / F1 / AP@0.5 (Ultralytics val, conf=0.25 inference)",
                  fontsize=10.5, fontweight="bold", pad=10)
    cls_names = d1["settings"]["class_order"]
    pc = extra["per_class"]
    col2 = ["Class", "P\n(common pt)", "R\n(common pt)", "F1", "AP@0.5"]
    rows2 = []
    for c in cls_names:
        p = pc[c]["precision"]
        r = pc[c]["recall"]
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        rows2.append([c, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}", f"{pc[c]['ap50']:.4f}"])
    tbl2 = ax2.table(cellText=rows2, colLabels=col2, loc="center", cellLoc="center")
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(9)
    tbl2.scale(1, 2.0)
    for (r, c_), cell in tbl2.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c5f9e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            ap = float(rows2[r - 1][4])
            g = 0.4 + 0.5 * ap
            cell.set_facecolor((1 - g * 0.25, 1 - g * 0.05, g * 0.5 + 0.5))

    ax3 = fig.add_axes([0.05, 0.03, 0.9, 0.36])
    ax3.axis("off")
    runs = extra["latency"]["runs"]
    note = (
        "【指標定義說明】\n\n"
        "mAP@0.5：Ultralytics val() 內部以低置信度（如 conf=0.001）掃描 Precision-Recall 曲線，\n"
        "  各類別 Average Precision（IoU 門檻 0.5）的 macro 平均。此為 Ultralytics 常用低置信度驗證設定，\n"
        "  與 COCO 官方協議相近但並非完全等同。兩次評估結果：\n"
        f"  低置信度 val (conf=0.001)   → mAP@0.5={map_cmp['conf_0001']['map50']:.4f}\n"
        f"  報告門檻 val (conf=0.25)    → mAP@0.5={m['map50']:.4f}（conf 截斷低信心預測，AP 略低 0.006）\n\n"
        "P / R（Table 1 & 2）：Ultralytics ap_per_class 以 smooth(mean_f1_curve, 0.1).argmax()\n"
        "  找出一個所有類別共用的最佳 confidence 操作點 i，box.mp / box.mr 為各類別在該共同點\n"
        "  下 Precision / Recall 的 macro 平均（非各類別分別選擇自己的最佳門檻）。\n\n"
        "批次大小：訓練 batch=16；evaluate.py 推論與 val batch=1。\n\n"
        "Latency（三次獨立量測，各 100 試次，batch=1，imgsz=320，含 NMS，不含讀檔）：\n"
        f"  Run 1={runs[0]:.3f} ms, Run 2={runs[1]:.3f} ms, Run 3={runs[2]:.3f} ms\n"
        f"  Mean={extra['latency']['mean_ms']:.3f} ms, Std={extra['latency']['std_ms']:.3f} ms\n"
        f"  裝置：{extra['latency']['device']}"
    )
    ax3.text(0.0, 1.0, note, va="top", ha="left", fontsize=8.5,
             transform=ax3.transAxes, linespacing=1.6)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 3: methods ───────────────────────────────────────────────────────────

def methods_page(pdf):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.07, 0.03, 0.86, 0.94])
    ax.axis("off")

    ax.text(0.5, 0.99, "方法說明", ha="center", va="top", fontsize=14,
            fontweight="bold", transform=ax.transAxes)

    content = (
        "1. 資料集\n\n"
        "使用課程提供的 FactoryVision Public Dataset，偵測子集共 6 類鋼板表面瑕疵：\n"
        "crazing、inclusion、patches、pitted_surface、rolled_in_scale、scratches。\n"
        "訓練集：1,260 張，2,924 個框；Validation：270 張，641 個框。\n"
        "沿用官方 train / validation 分割，不重新切割，training 只使用 train 資料。\n\n"
        "各類別訓練圖片數：crazing 210、inclusion 269、patches 240、pitted_surface 211、\n"
        "rolled_in_scale 210、scratches 210（分布大致均衡，無明顯樣本數不均）。\n\n"
        "【官方資料集影像重疊】\n"
        "官方分割中存在像素完全相同的影像：train/TRN_0504.png 與 validation/VAL_0101.png\n"
        "（SHA-256：7fcda1f...，均 46,717 bytes）。兩者標註略有不同（官方資料本身差異）。\n"
        "保留官方分割。詳見 results/dataset_audit.json。\n\n"
        "2. 偵測架構（YOLOv8n）\n\n"
        "Detector：YOLOv8n（Ultralytics 8.3.239），COCO pretrained fine-tune。\n"
        "全層可訓練，不凍結。Input size：320 x 320（32 的倍數）。\n"
        "depth_multiple=0.33，width_multiple=0.25，nc=6，3,006,818 params（fused），8.1 GFLOPs。\n"
        "架構三大模組（詳見第 4 頁）：Backbone (C2f/SPPF)、PANet Neck、anchor-free Detect Head。\n\n"
        "3. 訓練設定\n\n"
        "epochs=100，batch=16，lr0=0.01，weight_decay=0.0005，seed=42，deterministic=True。\n"
        "影像 preprocessing：Ultralytics 預設 letterbox resize + 歸一化至 [0,1]。\n"
        "close_mosaic=10（Ultralytics 預設）：最後 10 epoch 關閉 mosaic augmentation；\n"
        "其他 augmentation（如 flips、HSV）仍可能啟用，取決於 Ultralytics 版本設定。\n\n"
        "4. 選模標準\n\n"
        "以 val mAP@0.5 最高的 epoch 作為最佳（非 Ultralytics 預設 mAP@0.5:0.95）。\n"
        "從 results.csv 的 metrics/mAP50(B) 取最高值，同分取較早 epoch。\n"
        "選定後呼叫 strip_optimizer，checkpoint 從 ~17.6 MB 降至 5.93 MB。\n\n"
        "5. 評估指標說明\n\n"
        "mAP@0.5（主要）：Ultralytics val() 低置信度設定（如 conf=0.001）掃描 PR 曲線，\n"
        "計算各類別 AP（IoU >= 0.50）後 macro 平均。\n\n"
        "NMS IoU 與評估 IoU 是不同概念：NMS IoU=0.7 用於抑制重疊預測框（非合併）；\n"
        "評估 IoU=0.5 用於判斷預測框是否命中 GT（TP/FP 判定標準）。\n\n"
        "P / R（Ultralytics box.mp / box.mr）：Ultralytics ap_per_class 以\n"
        "smooth(mean_f1_curve, 0.1).argmax() 找出一個所有類別共用的 confidence 操作點，\n"
        "P/R 為各類別在該共同點下的 macro 平均，不等同於固定 conf=0.25 的 P/R。\n\n"
        "Micro P/R（threshold sweep）：visualize.py 合計全部框；IoU >= 0.50 才計 TP；\n"
        "0.10 <= IoU < 0.50 且同類別計為 LOC（同時計入 1 FP 與 1 FN）。\n"
        "此定義與 Ultralytics P/R 不同，不可直接比較。"
    )
    ax.text(0.0, 0.94, content, va="top", ha="left", fontsize=9,
            transform=ax.transAxes, linespacing=1.65)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 4: architecture detail ───────────────────────────────────────────────

def architecture_page(pdf, extra):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.05, 0.03, 0.90, 0.94])
    ax.axis("off")

    ax.text(0.5, 0.99, "YOLOv8n 模型架構詳細說明", ha="center", va="top",
            fontsize=14, fontweight="bold", transform=ax.transAxes)

    arch = extra["arch"]
    lat  = extra["latency"]
    fps = 1000 / lat["mean_ms"]
    content = (
        f"模型：YOLOv8n（nano）\n"
        f"Classes (nc)：{arch['nc']}　depth_multiple：{arch['depth_multiple']}　"
        f"width_multiple：{arch['width_multiple']}\n"
        f"Parameters：3,006,818（fused model）　GFLOPs：8.1\n"
        f"Total fused layers：{arch['total_layers']}\n\n"
        "架構三大模組\n\n"
        "【Backbone — CSP-DarkNet (C2f)，層 0-9】\n"
        "  層 0：Conv-BN-SiLU stem（input 320 -> 160，stride=2）。\n"
        "  層 1-8：三段 Conv（stride=2 downsampling）+ C2f（特徵融合）。\n"
        "    C2f（Cross Stage Partial Fusion）結構：\n"
        "      ① C2f.cv1：1x1 Conv，將輸入 split 為兩半\n"
        "      ② 其中一半通過 n 個 Bottleneck（n=1 for depth=0.33）\n"
        "      ③ Bottleneck 內部：3x3 standard Conv -> 3x3 standard Conv\n"
        "         （標準卷積，groups=1，非 depthwise；Backbone C2f 的 shortcut/殘差連接 add=True）\n"
        "      ④ 兩支路 concat，再以 1x1 Conv 整合（C2f.cv2）\n"
        "    C2f 保留一條直通分支（CSP 設計），減少重複計算、保留梯度流。\n"
        "  層 9：SPPF（Spatial Pyramid Pooling-Fast）：三次連續 5x5 max-pool\n"
        "         結果 concat，捕捉多尺度感受野，不改變 feature map 尺寸。\n\n"
        "【Neck — PANet（Path Aggregation Network），層 10-21】\n"
        "  Top-down FPN 路徑（深層語意 -> 淺層位置細節）：\n"
        "    SPPF -> Upsample(2x) -> Concat(P4) -> C2f（層 10-12）\n"
        "          -> Upsample(2x) -> Concat(P3) -> C2f（層 13-15）\n"
        "  Bottom-up 路徑（淺層細節 -> 深層語意）：\n"
        "    P3_fused -> Conv(stride=2) -> Concat(P4_fused) -> C2f（層 16-18）\n"
        "              -> Conv(stride=2) -> Concat(P5_fused) -> C2f（層 19-21）\n"
        "  PANet 雙向路徑讓各尺度的語意資訊與位置資訊充分融合。\n"
        "  Neck 的 C2f shortcut=False（無殘差），與 Backbone 不同。\n\n"
        "【Head — Anchor-free Decoupled Detect，層 22】\n"
        "  三尺度輸出：P3=40x40（小目標），P4=20x20，P5=10x10（大目標）。\n"
        "  Anchor-free：每格點直接回歸框的四個偏移量，不需預設 anchor 大小。\n"
        "  Decoupled：分類分支（Sigmoid + BCE）與回歸分支（DFL）獨立運算。\n"
        "  DFL（Distribution Focal Loss）：把 bbox 偏移量建模為離散概率分佈，\n"
        "  提升邊界框精度（相較傳統直接回歸更穩定）。\n\n"
        f"推論延遲（三次獨立量測，各 100 試次，batch=1，imgsz=320，含 NMS，不含讀檔）\n"
        f"  裝置：{lat['device']}\n"
        f"  Run 1：{lat['runs'][0]:.3f} ms\n"
        f"  Run 2：{lat['runs'][1]:.3f} ms\n"
        f"  Run 3：{lat['runs'][2]:.3f} ms\n"
        f"  Mean = {lat['mean_ms']:.3f} ms　Std = {lat['std_ms']:.3f} ms\n"
        f"  理論處理速率（1 frame at a time）：{fps:.1f} FPS\n"
        "  注意：此為逐張順序推論的換算值，非工廠產線實際吞吐量。"
    )
    ax.text(0.0, 0.93, content, va="top", ha="left", fontsize=9,
            transform=ax.transAxes, linespacing=1.65)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 5: training curves ───────────────────────────────────────────────────

def training_curves_page(pdf):
    curves_path = RESULTS_DIR / "D1_curves.png"
    if not curves_path.is_file():
        return
    img = load_img(curves_path)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title("Figure 1: D1 Training and Validation Curves (100 Epochs)",
                 fontsize=12, fontweight="bold", pad=8)
    fig.text(0.5, 0.01,
             "左：訓練與 validation 總 loss（box + cls + dfl）。右：validation mAP@0.5 與 mAP@0.5:0.95。\n"
             "Ultralytics 在訓練時使用低置信度設定計算 val mAP。選模標準：val mAP@0.5 最高的 epoch"
             "（第 100 epoch，mAP@0.5=0.7670）。\n"
             "正式 evaluate.py 以 conf=0.25 重新評估，得 mAP@0.5=0.7608（差異 0.006，由 conf 截斷所致）。",
             ha="center", va="bottom", fontsize=8.5, linespacing=1.5)
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 6: threshold sweep ───────────────────────────────────────────────────

def threshold_sweep_page(pdf, viz):
    sweep = viz["threshold_sweep"]
    confs = [s["conf_threshold"] for s in sweep]
    precs = [s["precision"] for s in sweep]
    recs  = [s["recall"]    for s in sweep]
    f1s   = [_f1(s["tp"], s["fp"], s["fn"]) for s in sweep]  # from TP/FP/FN, no hardcoding

    best_f1, best_conf = _best_f1_conf(sweep)
    # Row index (1-based for table) of the best-F1 and the official conf=0.25
    best_row = next(i + 1 for i, s in enumerate(sweep) if abs(s["conf_threshold"] - best_conf) < 1e-6)
    report_row = next((i + 1 for i, s in enumerate(sweep) if abs(s["conf_threshold"] - 0.25) < 1e-6), None)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.suptitle("Figure 2: Confidence Threshold Sweep (NMS IoU=0.7, micro P/R/F1)",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.plot(confs, precs, "o-", color="#e05c2a", label="Precision")
    ax.plot(confs, recs,  "s-", color="#2a7ae0", label="Recall")
    ax.plot(confs, f1s,   "^-", color="#2ab830", label="F1")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Micro P / R / F1 vs Confidence Threshold")
    ax.set_xlim(-0.02, 0.9)
    ax.set_ylim(0, 1.05)
    ax.axvline(0.25, color="gray", linestyle="--", linewidth=0.9, label="報告門檻 0.25")
    ax.axvline(best_conf, color="#2ab830", linestyle=":", linewidth=0.9,
               label=f"最高 F1 ({best_conf:.2f})")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.axis("off")
    ax2.set_title("Table 3: Micro P/R/F1 at Each Conf Threshold", pad=10)
    col_labels = ["Conf", "TP", "FP", "FN", "Precision", "Recall", "F1"]
    rows = []
    for s, f1 in zip(sweep, f1s):
        rows.append([f"{s['conf_threshold']:.2f}", str(s["tp"]), str(s["fp"]), str(s["fn"]),
                     f"{s['precision']:.4f}", f"{s['recall']:.4f}", f"{f1:.4f}"])
    tbl = ax2.table(cellText=rows, colLabels=col_labels,
                    loc="center", cellLoc="center", bbox=[0.0, 0.1, 1.0, 0.75])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2c5f9e")
            cell.set_text_props(color="white", fontweight="bold")
        elif r == best_row:
            cell.set_facecolor("#d4edda")  # green for highest F1
        elif report_row and r == report_row:
            cell.set_facecolor("#fff0cc")  # yellow for official conf=0.25
        else:
            cell.set_facecolor("#f7f9fc")

    fig.text(0.5, 0.02,
             "此處 P/R 為 micro-averaged（全部框合計 TP/FP/FN），與 Table 1 Ultralytics P/R 定義不同，不可直接比較。\n"
             "IoU >= 0.50 才算 TP；0.10 <= IoU < 0.50 且同類別計為 LOC（同時計入 1 FP 與 1 FN）。\n"
             f"F1 = 2*TP / (2*TP + FP + FN)，直接從 TP/FP/FN 計算。"
             f"本掃描最高 F1={best_f1:.4f} @ conf={best_conf:.2f}（綠色列）；"
             f"報告採用 conf=0.25（黃色列），理由見第 7 頁 Q3。",
             ha="center", va="bottom", fontsize=8.5, linespacing=1.5)

    fig.tight_layout(rect=[0, 0.11, 1, 0.95])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 7: teacher's 5 questions ────────────────────────────────────────────

def five_questions_page(pdf, d1, viz, extra):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.07, 0.03, 0.86, 0.94])
    ax.axis("off")

    ax.text(0.5, 0.99, "失敗分析與部署評估（老師提問回答）",
            ha="center", va="top", fontsize=14, fontweight="bold",
            transform=ax.transAxes)

    lat = extra["latency"]
    sweep = viz["threshold_sweep"]
    fps = 1000 / lat["mean_ms"]

    # Build F1 table from TP/FP/FN — no hardcoding
    sweep_lines = []
    for s in sweep:
        f1 = _f1(s["tp"], s["fp"], s["fn"])
        sweep_lines.append(
            f"    conf={s['conf_threshold']:.2f}：P={s['precision']:.4f}，"
            f"R={s['recall']:.4f}，F1={f1:.4f}"
        )
    best_f1, best_conf = _best_f1_conf(sweep)

    # conf=0.25 and conf=0.50 specific numbers for justification
    s25 = next(s for s in sweep if abs(s["conf_threshold"] - 0.25) < 1e-6)
    s50 = next(s for s in sweep if abs(s["conf_threshold"] - 0.50) < 1e-6)
    fn_diff = s50["fn"] - s25["fn"]   # extra FN at conf=0.50 vs conf=0.25
    fp_diff = s25["fp"] - s50["fp"]   # extra FP at conf=0.25 vs conf=0.50

    content = (
        "Q1. 模型在哪些情況下容易漏偵測（FN）？原因分析。\n\n"
        "    本實驗 5 個記錄案例中，2 個為 FN（VAL_0001、VAL_0003），均屬 crazing 類別。\n"
        f"   crazing 的 Recall（best-F1 common point）= 0.2549，AP50=0.4302。\n"
        "    注意：各類別訓練圖片數大致均衡（crazing 210 張，與 rolled_in_scale/scratches 相同），\n"
        "    因此 crazing 表現差的原因可能是視覺特性而非樣本數不足：\n"
        "    推測原因（待驗證）：\n"
        "    ① GT 框部分偏小（input 320px 下特徵圖訊號可能較弱），\n"
        "       confidence 低於 0.25 門檻被過濾；\n"
        "    ② crazing 為細小網狀紋理，與背景對比低，可能導致特徵不易學習。\n"
        "    改善方向（未驗證）：降低 conf 至 0.10–0.15 或增加 crazing 標注資料。\n\n"
        "Q2. 模型的 bbox 在哪些情況下容易定位偏移（LOC）？\n\n"
        "    LOC 案例（VAL_0006）：crazing 類別，IoU=0.4607（0.10 <= IoU < 0.50）。\n"
        "    GT=[11,15,178,85]，Prediction=[71,0,198,95]（右偏約 60px）。\n"
        "    推測原因（待驗證）：input_size=320 像素空間解析度可能不足；\n"
        "    模型傾向預測整體紋路區域而非精確 GT 範圍。\n"
        "    改善方向（未驗證）：升至 imgsz=416 可能改善，需實測確認。\n\n"
        "Q3. confidence threshold 如何影響 Precision / Recall？門檻選擇理由。\n\n"
        "    （以下 P/R/F1 為 micro-averaged，直接從 TP/FP/FN 計算）\n"
        + "\n".join(sweep_lines) + "\n"
        f"    本掃描最高 F1={best_f1:.4f} @ conf={best_conf:.2f}。\n\n"
        "    本報告採用 conf=0.25 而非最高 F1 的 conf=0.50，理由如下：\n"
        f"    conf=0.25 Recall={s25['recall']:.4f} vs conf=0.50 Recall={s50['recall']:.4f}，\n"
        f"    conf=0.25 多偵測 {fn_diff} 個真實瑕疵（較少漏報），代價是增加 {fp_diff} 個 FP。\n"
        "    工業瑕疵檢測中，漏報（FN）通常比誤報（FP）代價更高；\n"
        "    conf=0.25 搭配後續人工複檢可在降低漏報的同時控制誤報。\n"
        "    注意：此門檻未經實際產線驗證，為本次實驗的操作選擇。\n\n"
        "Q4. 此模型能否滿足生產線即時處理需求？\n\n"
        f"   實測延遲：mean={lat['mean_ms']:.3f} ms，std={lat['std_ms']:.3f} ms（{lat['device']}）。\n"
        f"   理論處理速率（1 frame at a time）：{fps:.1f} FPS。\n"
        "    一般工業相機幀率 15–30 FPS；若以此估算，CPU 端理論上已可達到。\n"
        "    注意：此為逐張順序推論的理論換算，非工廠產線實際吞吐量；\n"
        "    實際產線吞吐率取決於前處理、I/O、批次排程，需目標硬體實測確認。\n\n"
        "Q5. 此模型是否達到可部署標準？決策依據。\n\n"
        f"   整體 mAP@0.5=0.7608（conf=0.25 eval），P=0.759，R=0.700（common best-F1 pt）。\n"
        "    優勢：patches（AP50=0.944）、scratches（AP50=0.922）表現優異；\n"
        "    模型輕量（5.93 MB），推論快（< 20ms/frame on CPU）。\n"
        "    弱點：crazing AP50=0.430（Recall 僅 0.255），rolled_in_scale AP50=0.554。\n"
        "    建議：patches/scratches 可作為 baseline 部署；\n"
        "    crazing/rolled_in_scale 推測需增加標注資料後再上線（需驗證）。"
    )

    ax.text(0.0, 0.93, content, va="top", ha="left", fontsize=8.5,
            transform=ax.transAxes, linespacing=1.58)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── page 8: deployment analysis ──────────────────────────────────────────────

def deployment_analysis_page(pdf, d1, extra):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.07, 0.03, 0.86, 0.94])
    ax.axis("off")

    ax.text(0.5, 0.99, "部署工程分析（Engineering Tradeoffs）",
            ha="center", va="top", fontsize=14, fontweight="bold",
            transform=ax.transAxes)

    lat = extra["latency"]
    fps = 1000 / lat["mean_ms"]
    content = (
        "1. 模型尺寸選擇（YOLOv8n）\n\n"
        "   本次選用 YOLOv8n（nano）：depth=0.33、width=0.25，參數 3.0 M、GFLOPs 8.1。\n"
        "   本實驗尚未比較 YOLOv8s 或更大模型，因此無法確認升級是否值得。\n"
        "   若 crazing/rolled_in_scale 精度不足，升級模型規格是合理的後續方向，\n"
        "   但需在相同資料與評估條件下實測後才能得出結論。\n\n"
        "2. Input Size 選擇（320 vs 更大尺寸）\n\n"
        "   320x320 相較 640x640，理論 FLOP 約 1/4，推論速度顯著較快。\n"
        "   缺點：推測對 crazing 等小目標空間解析度可能不足，影響定位精度。\n"
        "   改善方向（未驗證）：升至 imgsz=416 後實測比較；本報告未做此對比。\n\n"
        "3. Checkpoint 大小（strip_optimizer 效果）\n\n"
        "   訓練完整 checkpoint：~17.6 MB（含 optimizer state）。\n"
        "   strip_optimizer 後：5.93 MB，只保留模型權重與 EMA 狀態。\n"
        "   適合嵌入式系統 OTA 更新，降低傳輸與儲存成本。\n\n"
        "4. 實測推論延遲\n\n"
        f"  量測環境：{lat['device']}\n"
        f"   三次獨立量測（各 100 trials，batch=1，imgsz=320，含 NMS，不含讀檔）：\n"
        f"   Run 1={lat['runs'][0]:.3f} ms，Run 2={lat['runs'][1]:.3f} ms，"
        f"Run 3={lat['runs'][2]:.3f} ms\n"
        f"   Mean={lat['mean_ms']:.3f} ms，Std={lat['std_ms']:.3f} ms\n"
        f"   理論處理速率（1 frame at a time）：{fps:.1f} FPS\n"
        "   注意：此為逐張順序推論的換算值，非工廠產線實際吞吐量；\n"
        "   實際產線吞吐率需在目標硬體上，考量 I/O 與排程策略後實測確認。\n\n"
        "5. 量化與加速（未驗證方向）\n\n"
        "   YOLOv8n 以 Conv 為主要算子，PyTorch 的 quantize_dynamic 主要針對 Linear/LSTM，\n"
        "   對 Conv-heavy 模型效益有限；建議考慮 TensorRT FP16 或 INT8 優化路徑。\n"
        "   ONNX export 後以 TensorRT 或 OpenVINO 優化是業界常見做法，\n"
        "   但本報告未實際測量加速效果，不作具體數值宣稱。\n\n"
        "6. 偵測後處理建議（規則型，不需重新訓練）\n\n"
        "   針對 crazing 高 FP 問題，可在後處理加入面積過濾或位置過濾。\n"
        "   此類後處理規則不影響模型權重，可快速調整 FP/FN 平衡（需結合實際場景驗證）。\n\n"
        "7. 部署環境建議摘要\n\n"
        "   短期（CPU 伺服器）：現有模型直接可用，~54 FPS 理論處理速率（已實測 CPU 延遲）。\n"
        "   中長期（邊緣 GPU）：ONNX + TensorRT 是合理的優化路徑但尚未驗證具體加速倍數。\n"
        "   精度提升：增加 crazing/rolled_in_scale 標注資料為首要改善方向（未驗證效果）。"
    )
    ax.text(0.0, 0.93, content, va="top", ha="left", fontsize=8.8,
            transform=ax.transAxes, linespacing=1.6)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── pages 9-13: val comparisons ───────────────────────────────────────────────

def val_comparison_pages(pdf, viz):
    comparisons = viz["comparisons"]
    fig_num = 3
    for i in range(0, len(comparisons), 2):
        pair = comparisons[i:i+2]
        ncols = len(pair)
        fig, axes = plt.subplots(1, ncols, figsize=(11, 6))
        if ncols == 1:
            axes = [axes]
        fig.suptitle(
            f"Figure {fig_num}: Validation Comparison (GT: green | Prediction: red)",
            fontsize=11, fontweight="bold")
        for ax, comp in zip(axes, pair):
            img_path = RESULTS_DIR / comp["file"]
            if img_path.is_file():
                ax.imshow(load_img(img_path))
            ax.axis("off")
            ax.set_title(comp["source"], fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        fig_num += 1


# ── pages 14-18: failure cases ────────────────────────────────────────────────

def failure_pages(pdf, viz):
    cases = viz["failure_cases"]
    type_zh = {"FP": "偽陽性 (False Positive)",
               "FN": "偽陰性 (False Negative)",
               "LOC": "定位不準 (Localization Error)"}
    type_desc = {
        "FP": "模型預測出一個框，但對應位置不存在符合的 GT（IoU < 0.50），屬多餘偵測。",
        "FN": "GT 框存在，但模型在 conf >= 0.25 的條件下未輸出任何符合的框，屬漏偵測。",
        "LOC": "模型預測出同類別的框，但 IoU 介於 0.10-0.50，定位偏移過大，"
               "同時計為 1 個 FP 與 1 個 FN。",
    }
    fig_start = 8

    for n, case in enumerate(cases, 1):
        kind = case["type"]
        fig = plt.figure(figsize=(10, 7.5))
        gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[4, 1.2])

        ax_img = fig.add_subplot(gs[0])
        img_path = RESULTS_DIR / case["file"]
        if img_path.is_file():
            ax_img.imshow(load_img(img_path))
        ax_img.axis("off")
        ax_img.set_title(
            f"Figure {fig_start + n - 1}: 失敗案例 {n} - {type_zh[kind]}  ({case['source']})",
            fontsize=11, fontweight="bold", pad=8)

        ax_txt = fig.add_subplot(gs[1])
        ax_txt.axis("off")

        lines = [f"類型：{type_zh[kind]}", f"來源影像：{case['source']}", ""]
        lines.append(type_desc[kind])
        lines.append("")

        if kind == "FP":
            p = case["prediction"]
            b = p["xyxy"]
            lines.append(f"預測框：類別={p['label']}，confidence={p['confidence']:.4f}，"
                         f"xyxy=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}]")
            lines.append("分析：模型在 crazing 紋路區域做出預測，但無對應 GT。\n"
                         "      原因推測（待驗證）：crazing 紋路特徵學習不穩定所致。")

        elif kind == "FN":
            g = case["ground_truth"]
            b = g["xyxy"]
            lines.append(f"GT 框：類別={g['label']}，"
                         f"xyxy=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}]")
            lines.append("分析：模型輸出 confidence 低於 0.25 門檻被過濾（漏報）。\n"
                         "      降低 conf 至 0.10 可提升 Recall（micro R=0.8534）但 FP 增至 703。")

        else:  # LOC
            g = case["ground_truth"]
            p = case["prediction"]
            bg, bp = g["xyxy"], p["xyxy"]
            lines.append(f"GT 框：類別={g['label']}，"
                         f"xyxy=[{bg[0]:.1f},{bg[1]:.1f},{bg[2]:.1f},{bg[3]:.1f}]")
            lines.append(f"預測框：類別={p['label']}，confidence={p['confidence']:.4f}，"
                         f"xyxy=[{bp[0]:.1f},{bp[1]:.1f},{bp[2]:.1f},{bp[3]:.1f}]")
            lines.append(f"IoU={case['iou']:.4f}（0.10 <= IoU < 0.50）")
            lines.append("分析：預測類別正確，但框位置右偏約 60px（定位偏移）。\n"
                         "      推測原因：input_size=320 解析度可能不足，DFL 對細長紋路邊界精度有限。")

        text = "\n".join(lines)
        ax_txt.text(0.01, 0.99, text, va="top", ha="left", fontsize=8.5,
                    transform=ax_txt.transAxes, linespacing=1.6)

        gs.tight_layout(fig, rect=[0, 0, 1, 1])
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    d1_path      = RESULTS_DIR / "D1.json"
    viz_path     = RESULTS_DIR / "D1_visualization.json"
    extra_path   = RESULTS_DIR / "extra_audit_data.json"
    map_cmp_path = RESULTS_DIR / "mAP_conf_comparison.json"

    for p in (d1_path, viz_path, extra_path, map_cmp_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found")

    d1      = json.loads(d1_path.read_text(encoding="utf-8"))
    viz     = json.loads(viz_path.read_text(encoding="utf-8"))
    extra   = json.loads(extra_path.read_text(encoding="utf-8"))
    map_cmp = json.loads(map_cmp_path.read_text(encoding="utf-8"))

    with PdfPages(OUT_PDF) as pdf:
        title_page(pdf, d1, extra, map_cmp)                # p1
        results_table_page(pdf, d1, extra, map_cmp)        # p2
        methods_page(pdf)                                   # p3
        architecture_page(pdf, extra)                      # p4
        training_curves_page(pdf)                          # p5
        threshold_sweep_page(pdf, viz)                     # p6
        five_questions_page(pdf, d1, viz, extra)           # p7
        deployment_analysis_page(pdf, d1, extra)           # p8
        val_comparison_pages(pdf, viz)                     # p9-13
        failure_pages(pdf, viz)                            # p14-18

        meta = pdf.infodict()
        meta["Title"]   = "Stage 3 Object Detection Report — Team05 D1"
        meta["Author"]  = "Team05"
        meta["Subject"] = "FactoryVision Final Project Stage 3"

    sz = OUT_PDF.stat().st_size
    print(f"Report saved to {OUT_PDF}  ({sz/1024:.0f} KB)")


if __name__ == "__main__":
    main()
