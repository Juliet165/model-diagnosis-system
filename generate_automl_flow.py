"""
Схема бесшовной интеграции Meta-ML Analyzer в AutoML-конвейер:
  arch_automl_flow.png  — путь пользователя (слева) + внутренний поток системы (справа)
"""
from __future__ import annotations
import os; os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "results" / "analytics"
OUT.mkdir(parents=True, exist_ok=True)

# ─── Вспомогательные функции ─────────────────────────────────────────────────

def box(ax, x, y, w, h, color, title, sub="",
        tfont=10, sfont=8, tc="white", sc="white",
        radius=0.03, zorder=3, alpha=1.0, border="white", lw=1.4):
    p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle=f"round,pad={radius}",
                       facecolor=color, edgecolor=border,
                       linewidth=lw, zorder=zorder, alpha=alpha)
    ax.add_patch(p)
    yo = h * 0.12 if sub else 0
    ax.text(x, y + yo, title, ha="center", va="center",
            fontsize=tfont, color=tc, fontweight="bold", zorder=zorder+1)
    if sub:
        ax.text(x, y - h * 0.22, sub, ha="center", va="center",
                fontsize=sfont, color=sc, alpha=0.9, style="italic", zorder=zorder+1)

def arr(ax, x1, y1, x2, y2, label="", lc="#555", lw=1.6,
        fs=8, lpos="mid", rad=0.0, ls="-"):
    style = f"arc3,rad={rad}"
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=lc, lw=lw,
                                connectionstyle=style,
                                linestyle=ls), zorder=3)
    if label:
        mx = (x1+x2)/2; my = (y1+y2)/2
        dy = 0.18 if lpos == "top" else (-0.18 if lpos == "bot" else 0)
        dx = 0.0
        ax.text(mx+dx, my+dy, label, ha="center", va="center",
                fontsize=fs, color=lc, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))

def section_rect(ax, x, y, w, h, color, label, fs=9.5):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.03",
                       facecolor=color, edgecolor="#999",
                       linewidth=1.2, zorder=1, alpha=0.15)
    ax.add_patch(p)
    ax.text(x + 0.15, y + h - 0.15, label,
            fontsize=fs, color="#333", va="top", ha="left",
            style="italic", fontweight="bold", zorder=2)

def divider(ax, x, y1, y2, color="#aaa"):
    ax.plot([x, x], [y1, y2], color=color, linewidth=1.5,
            linestyle="--", zorder=2)

# ─── Фигура ──────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(18, 11))
fig.patch.set_facecolor("#F5F6FA")
ax.set_xlim(0, 18); ax.set_ylim(0, 11)
ax.axis("off"); ax.set_facecolor("#F5F6FA")

# ── Фоновые зоны ─────────────────────────────────────────────────────────────
section_rect(ax,  0.2, 0.3, 4.2, 10.3, "#1A5276", "ПОЛЬЗОВАТЕЛЬ")
section_rect(ax,  4.6, 0.3, 8.3, 10.3, "#117A65", "AutoML-СИСТЕМА")
section_rect(ax, 13.1, 0.3, 4.7, 10.3, "#6C3483", "Meta-ML Analyzer")

# Вертикальные разделители
divider(ax, 4.55, 0.3, 10.6)
divider(ax, 13.05, 0.3, 10.6)

# ── КОЛОНКА 1: Пользователь ───────────────────────────────────────────────────

# Иконка пользователя
ax.text(2.3, 10.35, "👤", fontsize=26, ha="center", va="center")
ax.text(2.3, 9.85, "Пользователь", ha="center", fontsize=11,
        fontweight="bold", color="#1A5276")

# Шаги пользователя
steps_user = [
    (2.3, 8.8, "#2874A6", "1. Загружает\nдатасет", "CSV / таблица"),
    (2.3, 7.2, "#2874A6", "2. Ожидает\nрезультата", "≈ 10–60 сек."),
    (2.3, 5.5, "#2874A6", "3. Получает\nобученную модель", ".pkl / API endpoint"),
    (2.3, 4.0, "#117A65", "4. Читает\nдиагностический\nотчёт", "проблемы + вероятности"),
    (2.3, 2.5, "#784212", "5. Читает\nтекстовые\nрекомендации", "от LLM, на языке бизнеса"),
]
for x, y, c, t, s in steps_user:
    box(ax, x, y, 3.5, 0.95 if "\n\n" not in t else 1.1,
        c, t, s, tfont=9.5, sfont=8)

# Стрелки пользователя
for (_, ya, _, _, _), (_, yb, _, _, _) in zip(steps_user, steps_user[1:]):
    arr(ax, 2.3, ya - 0.5, 2.3, yb + 0.55, lc="#1A5276")

# ── КОЛОНКА 2: AutoML система ─────────────────────────────────────────────────

ax.text(8.75, 10.35, "⚙️", fontsize=22, ha="center", va="center")
ax.text(8.75, 9.85, "AutoML-система", ha="center", fontsize=11,
        fontweight="bold", color="#117A65")

steps_automl = [
    (8.75, 8.8,  "#0E6655", "Предобработка\nданных",        "заполнение пропусков\nkодирование признаков"),
    (8.75, 7.2,  "#0E6655", "Перебор\nалгоритмов",          "LR · RF · GBM · NN\n(AutoML search)"),
    (8.75, 5.6,  "#0E6655", "Обучение\nлучшей модели",      "на train-выборке\n(stratified split)"),
    (8.75, 4.1,  "#117A65", "Расчёт метрик\nна тест-выборке","accuracy · F1 · ROC-AUC\ntrain_score · gap · ..."),
    (8.75, 2.55, "#1F618D", "POST /predict\n→ Meta-ML API",  "JSON: {metrics, task_type}\n← без участия пользователя"),
]
for x, y, c, t, s in steps_automl:
    box(ax, x, y, 3.6, 1.05, c, t, s, tfont=9.5, sfont=8)

for (_, ya, _, _, _), (_, yb, _, _, _) in zip(steps_automl, steps_automl[1:]):
    arr(ax, 8.75, ya - 0.55, 8.75, yb + 0.55, lc="#117A65")

# ── КОЛОНКА 3: Meta-ML Analyzer ───────────────────────────────────────────────

ax.text(15.45, 10.35, "🧠", fontsize=22, ha="center", va="center")
ax.text(15.45, 9.85, "Meta-ML Analyzer", ha="center", fontsize=11,
        fontweight="bold", color="#6C3483")

steps_meta = [
    (15.45, 8.8,  "#6C3483", "Feature\nEngineering",         "124 мета-признака\n(метрики + task_type OHE)"),
    (15.45, 7.25, "#6C3483", "Инференс\nмета-модели",        "MultiOutputClassifier\n29 откалибр. вероятностей"),
    (15.45, 5.7,  "#4A235A", "Маскирование\nметок",          "только применимые\nдля данного task_type"),
    (15.45, 4.2,  "#784212", "LLM-модуль",                   "промпт = диагноз+метрики\n→ текст на естественном языке"),
    (15.45, 2.65, "#117A65", "JSON-ответ\nавтомль-системе",  "issues · probas · report\n→ обратно в AutoML pipeline"),
]
for x, y, c, t, s in steps_meta:
    box(ax, x, y, 3.6, 1.05, c, t, s, tfont=9.5, sfont=8)

for (_, ya, _, _, _), (_, yb, _, _, _) in zip(steps_meta, steps_meta[1:]):
    arr(ax, 15.45, ya - 0.55, 15.45, yb + 0.55, lc="#6C3483")

# ── ГОРИЗОНТАЛЬНЫЕ СТРЕЛКИ МЕЖДУ КОЛОНКАМИ ────────────────────────────────────

# Пользователь → AutoML: загрузка датасета
arr(ax, 4.05, 8.8, 6.95, 8.8, "датасет", lc="#2874A6", lw=2.0, fs=9)

# AutoML → Meta-ML: POST /predict с метриками
arr(ax, 10.55, 2.55, 13.65, 8.8, "JSON\n{metrics}", lc="#1F618D", lw=2.0, fs=9, rad=-0.25)

# Meta-ML → AutoML: JSON-ответ
arr(ax, 13.65, 2.65, 10.55, 2.55, "диагноз +\nотчёт LLM", lc="#117A65", lw=2.0, fs=9, rad=-0.25)

# AutoML → Пользователь: итог
arr(ax, 6.95, 4.1, 4.05, 4.0, "готовая\nмодель", lc="#0E6655", lw=2.0, fs=9)
arr(ax, 6.95, 2.55, 4.05, 2.5, "диагностика\n+ рекомендации", lc="#784212", lw=2.0, fs=9)

# ── Выноска «без участия пользователя» ───────────────────────────────────────
ax.annotate("Метрики передаются\nавтоматически\n(без ввода вручную)",
            xy=(13.1, 5.7), xytext=(11.1, 6.6),
            fontsize=8.5, color="#6C3483", ha="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#F5EEF8",
                      ec="#6C3483", lw=1.2, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color="#6C3483",
                            lw=1.3, connectionstyle="arc3,rad=0.15"),
            zorder=6)

# ── Легенда ───────────────────────────────────────────────────────────────────
ax.add_patch(FancyBboxPatch((0.2, 0.02), 17.6, 0.55,
             boxstyle="round,pad=0.02", facecolor="white",
             edgecolor="#ccc", linewidth=1, zorder=5))
items = [
    (1.2,  "#2874A6", "Действия пользователя"),
    (4.4,  "#0E6655", "AutoML-обработка"),
    (7.5,  "#1F618D", "Автом. вызов API"),
    (10.6, "#6C3483", "Meta-ML диагностика"),
    (13.8, "#784212", "LLM-интерпретация"),
    (16.6, "#117A65", "Итоговый ответ"),
]
for cx, col, lbl in items:
    ax.add_patch(plt.Rectangle((cx - 0.2, 0.17), 0.35, 0.22,
                 facecolor=col, zorder=6, linewidth=0))
    ax.text(cx + 0.25, 0.28, lbl, fontsize=8, va="center",
            color="#333", zorder=7)

plt.tight_layout(pad=0.2)
plt.savefig(OUT / "arch_automl_flow.png", dpi=140, bbox_inches="tight",
            facecolor="#F5F6FA")
plt.close()
print(f"✓ arch_automl_flow.png → {OUT}/")
