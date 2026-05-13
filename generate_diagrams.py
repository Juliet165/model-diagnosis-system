"""
Генерирует две архитектурные диаграммы для дипломной работы:
  arch_c4.png       — C4 Context + Container (два уровня на одном рисунке)
  arch_flow.png     — Общая схема потока данных (offline + online pipeline)
"""
from __future__ import annotations
import os; os.environ["MPLCONFIGDIR"] = "/tmp/mpl"
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

OUT = Path(__file__).resolve().parent / "results" / "analytics"
OUT.mkdir(parents=True, exist_ok=True)

# ─── Вспомогательные функции ────────────────────────────────────────────────

def rounded_box(ax, x, y, w, h, color, text, subtext="", text_color="white",
                fontsize=10, subfontsize=8, radius=0.04, zorder=3, alpha=1.0,
                border_color=None):
    fancy = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad={radius}",
        facecolor=color, edgecolor=border_color or "white",
        linewidth=1.5, zorder=zorder, alpha=alpha
    )
    ax.add_patch(fancy)
    if subtext:
        ax.text(x, y + h * 0.10, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight="bold",
                zorder=zorder + 1)
        ax.text(x, y - h * 0.22, subtext, ha="center", va="center",
                fontsize=subfontsize, color=text_color, alpha=0.88,
                zorder=zorder + 1, style="italic")
    else:
        ax.text(x, y, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight="bold",
                zorder=zorder + 1)

def arrow(ax, x1, y1, x2, y2, label="", color="#555", lw=1.5,
          arrowstyle="-|>", labelside="top", fontsize=8, zorder=2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=arrowstyle, color=color,
                                lw=lw, connectionstyle="arc3,rad=0.0"),
                zorder=zorder)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dy = 0.03 if labelside == "top" else -0.03
        ax.text(mx, my + dy, label, ha="center", va="center",
                fontsize=fontsize, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                zorder=zorder + 1)

def section_bg(ax, x, y, w, h, color, label, fontsize=9):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02",
        facecolor=color, edgecolor="#aaa", linewidth=1,
        zorder=1, alpha=0.18
    )
    ax.add_patch(rect)
    ax.text(x + 0.02, y + h - 0.03, label,
            fontsize=fontsize, color="#444", va="top", ha="left",
            style="italic", zorder=2)


# ════════════════════════════════════════════════════════════════════════════
# РИСУНОК 1 — C4 Context + Container
# ════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.patch.set_facecolor("#F8F9FA")

# ── ЛЕВАЯ ПАНЕЛЬ: C4 Level 1 — Context ──────────────────────────────────────
ax = axes[0]
ax.set_xlim(0, 10); ax.set_ylim(0, 9)
ax.set_aspect("equal"); ax.axis("off")
ax.set_facecolor("#F8F9FA")

# Заголовок уровня
ax.text(5, 8.6, "Уровень 1 — Контекст (C4 Context)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#333")
ax.text(5, 8.2, "Система в окружении пользователей и внешних зависимостей",
        ha="center", va="center", fontsize=9, color="#666", style="italic")

# Граница системы
system_bg = FancyBboxPatch((2.5, 2.8), 5, 3.5,
    boxstyle="round,pad=0.05", facecolor="#EBF5FB",
    edgecolor="#2980B9", linewidth=2, linestyle="--", zorder=1)
ax.add_patch(system_bg)
ax.text(5.0, 6.55, "[ Система: Meta-ML Analyzer ]",
        ha="center", fontsize=9.5, color="#2980B9", style="italic", fontweight="bold")

# Пользователи
rounded_box(ax, 1.2, 6.5, 1.6, 0.95, "#1A5276",
            "ML-инженер /\nData Scientist", "[Пользователь]",
            fontsize=8.5, subfontsize=7.5, radius=0.05)
rounded_box(ax, 1.2, 4.5, 1.6, 0.95, "#1A5276",
            "Бизнес-\nаналитик", "[Пользователь]",
            fontsize=8.5, subfontsize=7.5, radius=0.05)

# Внешние системы
rounded_box(ax, 8.8, 6.5, 1.6, 0.95, "#717D7E",
            "LLM API\n(OpenAI / Groq)", "[Внешняя система]",
            fontsize=8.5, subfontsize=7.5, radius=0.05)
rounded_box(ax, 8.8, 4.5, 1.6, 0.95, "#717D7E",
            "Облачный\nхостинг", "Render.com",
            fontsize=8.5, subfontsize=7.5, radius=0.05)

# Основная система
rounded_box(ax, 5.0, 4.55, 3.6, 1.6, "#1F618D",
            "Meta-ML Analyzer", "Веб-сервис анализа\nкачества ML-моделей",
            fontsize=10, subfontsize=8.5, radius=0.06)

# Стрелки
arrow(ax, 2.05, 6.5, 3.15, 5.2, "Вводит метрики\nи тип задачи", color="#2980B9", fontsize=8)
arrow(ax, 2.05, 4.5, 3.15, 4.2, "Читает\nотчёт", color="#2980B9", fontsize=8)
arrow(ax, 5.0, 5.35, 5.0, 6.0, "Структурированный\nдиагноз + отчёт",
      color="#1A5276", fontsize=8, labelside="top")
arrow(ax, 6.82, 5.1, 7.95, 6.1, "HTTPS JSON\n(промпт)", color="#717D7E", fontsize=7.5)
arrow(ax, 7.95, 6.2, 6.82, 5.3, "Текстовая\nинтерпретация", color="#717D7E", fontsize=7.5, labelside="top")
arrow(ax, 5.0, 3.75, 5.0, 3.15, "Развёрнут на", color="#717D7E", fontsize=8)
arrow(ax, 7.95, 4.5, 6.85, 4.3, "", color="#717D7E", fontsize=8)

# Легенда
ax.add_patch(FancyBboxPatch((0.2, 0.15), 9.6, 0.75, boxstyle="round,pad=0.02",
             facecolor="white", edgecolor="#ccc", linewidth=1, zorder=5))
for cx, col, lbl in [(1.0, "#1A5276", "Пользователь"),
                      (3.5, "#1F618D", "Система (разрабатываемая)"),
                      (6.5, "#717D7E", "Внешняя система")]:
    ax.add_patch(plt.Rectangle((cx - 0.25, 0.32), 0.45, 0.28,
                 facecolor=col, zorder=6, linewidth=0))
    ax.text(cx + 0.32, 0.46, lbl, fontsize=8, va="center", color="#333", zorder=7)

# ── ПРАВАЯ ПАНЕЛЬ: C4 Level 2 — Container ────────────────────────────────────
ax = axes[1]
ax.set_xlim(0, 10); ax.set_ylim(0, 9)
ax.set_aspect("equal"); ax.axis("off")
ax.set_facecolor("#F8F9FA")

ax.text(5, 8.6, "Уровень 2 — Контейнеры (C4 Container)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#333")
ax.text(5, 8.2, "Основные исполняемые компоненты системы",
        ha="center", va="center", fontsize=9, color="#666", style="italic")

# Граница системы
ax.add_patch(FancyBboxPatch((1.2, 0.9), 7.6, 6.8,
    boxstyle="round,pad=0.05", facecolor="#EBF5FB",
    edgecolor="#2980B9", linewidth=2, linestyle="--", zorder=1))
ax.text(5.0, 7.9, "[ Meta-ML Analyzer ]",
        ha="center", fontsize=9.5, color="#2980B9", style="italic", fontweight="bold")

# Пользователь (внешний)
rounded_box(ax, 1.1, 5.8, 1.5, 0.85, "#1A5276",
            "Пользователь", "[Person]", fontsize=9, subfontsize=7.5, radius=0.05)

# Контейнеры
rounded_box(ax, 4.0, 6.5, 2.8, 1.0, "#2E86C1",
            "React / TypeScript SPA", "[Container: Frontend]\nVite · браузер",
            fontsize=9, subfontsize=7.5, radius=0.05)

rounded_box(ax, 4.0, 4.6, 2.8, 1.0, "#1A5276",
            "FastAPI Backend", "[Container: API Server]\nPython 3.12 · uvicorn",
            fontsize=9, subfontsize=7.5, radius=0.05)

rounded_box(ax, 2.0, 2.9, 2.2, 1.0, "#117A65",
            "Мета-модель", "[Container: ML Model]\nMultiOutputClassifier\nLightGBM · .pkl",
            fontsize=8.5, subfontsize=7, radius=0.05)

rounded_box(ax, 6.0, 2.9, 2.2, 1.0, "#117A65",
            "Labeled Data Store", "[Container: File Store]\nCSV мета-датасет\n20 658 записей",
            fontsize=8.5, subfontsize=7, radius=0.05)

# Внешняя LLM
rounded_box(ax, 8.7, 4.6, 1.5, 0.85, "#717D7E",
            "LLM API", "[External]\nOpenAI / Groq",
            fontsize=8.5, subfontsize=7.5, radius=0.05)

# Стрелки
arrow(ax, 1.9, 5.8, 2.5, 6.85, "HTTPS\nзапрос", color="#2980B9", fontsize=8)
arrow(ax, 2.5, 6.6, 1.9, 5.95, "HTML/JS\nответ", color="#2980B9", fontsize=8)
arrow(ax, 4.0, 6.0, 4.0, 5.1, "POST /predict\n(JSON)", color="#1A5276", fontsize=8)
arrow(ax, 4.5, 5.1, 4.5, 6.0, "Диагноз\n+ отчёт", color="#1A5276", fontsize=8, labelside="top")
arrow(ax, 3.0, 4.15, 2.5, 3.4, "predict(X)", color="#117A65", fontsize=8)
arrow(ax, 2.5, 3.3, 3.0, 4.05, "proba[29]", color="#117A65", fontsize=8, labelside="top")
arrow(ax, 5.0, 4.15, 5.5, 3.4, "read", color="#117A65", fontsize=8)
arrow(ax, 7.95, 4.6, 6.95, 4.85, "HTTPS\n(промпт)", color="#717D7E", fontsize=8)
arrow(ax, 6.95, 4.7, 7.95, 4.45, "Текст", color="#717D7E", fontsize=8)

# Легенда
ax.add_patch(FancyBboxPatch((0.2, 0.05), 9.6, 0.7, boxstyle="round,pad=0.02",
             facecolor="white", edgecolor="#ccc", linewidth=1, zorder=5))
for cx, col, lbl in [(1.0, "#1A5276", "Пользователь/внешний"),
                      (3.5, "#2E86C1", "Frontend-контейнер"),
                      (6.0, "#117A65", "Backend-контейнер"),
                      (8.5, "#717D7E", "Внешняя система")]:
    ax.add_patch(plt.Rectangle((cx - 0.25, 0.22), 0.45, 0.28,
                 facecolor=col, zorder=6, linewidth=0))
    ax.text(cx + 0.32, 0.36, lbl, fontsize=7.5, va="center", color="#333", zorder=7)

plt.tight_layout(pad=0.5)
plt.savefig(OUT / "arch_c4.png", dpi=140, bbox_inches="tight",
            facecolor="#F8F9FA")
plt.close()
print("✓ arch_c4.png")


# ════════════════════════════════════════════════════════════════════════════
# РИСУНОК 2 — Общая схема потока данных (Offline + Online pipeline)
# ════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(17, 9))
fig.patch.set_facecolor("#FAFAFA")
ax.set_xlim(0, 17); ax.set_ylim(0, 9)
ax.axis("off"); ax.set_facecolor("#FAFAFA")

# ── Фоновые зоны ─────────────────────────────────────────────────────────

section_bg(ax, 0.15, 4.6, 7.7, 4.2, "#1F618D", "OFFLINE (обучение мета-модели)", fontsize=10)
section_bg(ax, 0.15, 0.2, 16.7, 4.2, "#117A65", "ONLINE (инференс / диагностика)", fontsize=10)
section_bg(ax, 8.1, 4.6, 8.75, 4.2, "#717D7E", "ВНЕШНИЕ СИСТЕМЫ И ХРАНИЛИЩА", fontsize=10)

# ══════════════════════════
# OFFLINE pipeline (верхняя часть)
# ══════════════════════════

# Синтетические данные
rounded_box(ax, 1.1, 7.6, 1.8, 0.9, "#2E86C1",
            "Синтетические\nмета-примеры", "8 типов задач\n~17 500 строк",
            fontsize=8.5, subfontsize=7.5)
# Реальные данные
rounded_box(ax, 1.1, 6.2, 1.8, 0.9, "#2E86C1",
            "Реальные AutoML\nзапуски (CSV)", "long-format\n3 130 строк",
            fontsize=8.5, subfontsize=7.5)

# Multi-expert labeling
rounded_box(ax, 3.35, 6.9, 1.9, 1.2, "#1A5276",
            "Multi-expert\nразметка", "5 экспертов\nhard + soft labels",
            fontsize=8.5, subfontsize=7.5)

# Унифицированный датасет
rounded_box(ax, 5.6, 6.9, 1.9, 1.2, "#0E6655",
            "Мета-датасет", "20 658 записей\n124 признака · 29 меток",
            fontsize=8.5, subfontsize=7.5)

# Обучение
rounded_box(ax, 3.35, 5.3, 1.9, 0.9, "#6C3483",
            "Обучение", "MultiOutputClassifier\n+ Platt calibration",
            fontsize=8.5, subfontsize=7.5)

# Модель
rounded_box(ax, 5.6, 5.3, 1.9, 0.9, "#6C3483",
            "meta_model_\nuniversal.pkl", "v3 · multi-expert\n29 голов LightGBM",
            fontsize=8.5, subfontsize=7.5)

# Стрелки offline
arrow(ax, 2.05, 7.6, 2.85, 7.25, "", color="#2E86C1", lw=1.5)
arrow(ax, 2.05, 6.2, 2.85, 6.55, "", color="#2E86C1", lw=1.5)
arrow(ax, 4.3, 6.9, 4.65, 6.9, "", color="#1A5276", lw=1.5)
arrow(ax, 5.6, 6.3, 5.6, 5.75, "train/test split", color="#0E6655", lw=1.5, fontsize=7.5)
arrow(ax, 4.65, 5.3, 4.3, 5.3, "", color="#6C3483", lw=1.5)  # датасет → обучение
arrow(ax, 4.3, 5.3, 4.3, 5.75, "", color="#6C3483", lw=1.5)  # датасет → обучение (вверх)
# на самом деле от датасета к обучению
ax.annotate("", xy=(4.3, 5.75), xytext=(5.15, 6.3),
            arrowprops=dict(arrowstyle="-|>", color="#6C3483", lw=1.5), zorder=2)
arrow(ax, 4.3, 5.3, 5.15, 5.3, "сохранение", color="#6C3483", lw=1.5, fontsize=7.5)

# ══════════════════════════
# ONLINE pipeline (нижняя часть)
# ══════════════════════════

# Пользователь
rounded_box(ax, 1.0, 2.2, 1.7, 1.2, "#1A5276",
            "Пользователь", "ML-инженер /\nData Scientist /\nБизнес-аналитик",
            fontsize=8.5, subfontsize=7.5)

# Frontend
rounded_box(ax, 3.1, 2.2, 1.8, 1.2, "#2874A6",
            "React SPA\n(Frontend)", "Выбор типа задачи\nВвод метрик\nВизуализация",
            fontsize=8.5, subfontsize=7.5)

# FastAPI
rounded_box(ax, 5.3, 2.2, 1.9, 1.2, "#1A5276",
            "FastAPI\nBackend", "POST /predict\nВалидация\nОркестрация",
            fontsize=8.5, subfontsize=7.5)

# Feature engineering
rounded_box(ax, 7.55, 2.2, 1.85, 1.2, "#117A65",
            "Feature\nEngineering", "124 мета-признака\n116 числовых\n+ 8 task-type",
            fontsize=8.5, subfontsize=7.5)

# Мета-модель (онлайн)
rounded_box(ax, 9.8, 2.2, 1.85, 1.2, "#6C3483",
            "Универсальная\nмета-модель", "predict_proba()\n29 откалибр.\nvероятностей",
            fontsize=8.5, subfontsize=7.5)

# Маскирование
rounded_box(ax, 12.05, 2.2, 1.85, 1.2, "#117A65",
            "Маскирование\nметок", "Фильтр по\nтипу задачи\n(task_labels)",
            fontsize=8.5, subfontsize=7.5)

# LLM
rounded_box(ax, 14.3, 2.2, 1.85, 1.2, "#784212",
            "LLM-модуль\n(OpenAI API)", "Промпт = диагноз\n+ метрики + тип\n→ текст отчёта",
            fontsize=8.5, subfontsize=7.5)

# Диагноз пользователю
rounded_box(ax, 3.1, 0.8, 1.8, 0.8, "#0E6655",
            "Диагноз +\nотчёт LLM", "JSON → Frontend\nКарточки проблем",
            fontsize=8.5, subfontsize=7.5)

# Стрелки online (прямой путь)
arrow(ax, 1.9, 2.2, 2.2, 2.2, "Метрики\nи тип", color="#2874A6", lw=1.8, fontsize=7.5)
arrow(ax, 4.0, 2.2, 4.4, 2.2, "POST\n/predict", color="#1A5276", lw=1.8, fontsize=7.5)
arrow(ax, 6.25, 2.2, 6.6, 2.2, "метрики\n(dict)", color="#117A65", lw=1.8, fontsize=7.5)
arrow(ax, 8.48, 2.2, 8.88, 2.2, "X[124]", color="#6C3483", lw=1.8, fontsize=7.5)
arrow(ax, 10.73, 2.2, 11.13, 2.2, "proba\n[0..1]×29", color="#117A65", lw=1.8, fontsize=7.5)
arrow(ax, 12.98, 2.2, 13.38, 2.2, "применимые\nпроблемы", color="#784212", lw=1.8, fontsize=7.5)

# Обратный путь (снизу)
arrow(ax, 14.3, 1.6, 12.05, 1.05, "текст\nинтерпретации", color="#784212", lw=1.5, fontsize=7.5)
arrow(ax, 12.05, 1.05, 5.3, 0.85, "JSON-ответ\n(диагноз + текст)", color="#1A5276", lw=1.5, fontsize=7.5)
arrow(ax, 5.3, 0.85, 4.0, 0.85, "", color="#2874A6", lw=1.5, fontsize=7.5)
arrow(ax, 4.0, 0.85, 3.15, 1.15, "отображение", color="#2874A6", lw=1.5, fontsize=7.5)
arrow(ax, 3.1, 1.2, 1.5, 1.75, "результат\nдиагностики", color="#1A5276", lw=1.5, fontsize=7.5)

# Стрелка: модель из offline → online
ax.annotate("", xy=(9.8, 2.82), xytext=(6.05, 4.85),
            arrowprops=dict(arrowstyle="-|>", color="#6C3483",
                            lw=1.8, linestyle="dashed",
                            connectionstyle="arc3,rad=0.2"),
            zorder=4)
ax.text(8.7, 3.9, "загрузка\nпри старте", fontsize=7.5, color="#6C3483",
        ha="center", style="italic", zorder=5,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))

# ══════════════════════════
# ПРАВАЯ ЗОНА: хранилища
# ══════════════════════════

rounded_box(ax, 11.5, 7.2, 2.0, 1.1, "#717D7E",
            "Облачный\nхостинг", "Render.com\nFrontend + Backend",
            fontsize=8.5, subfontsize=7.5)
rounded_box(ax, 14.2, 7.2, 2.0, 1.1, "#717D7E",
            "LLM Provider", "OpenAI / Groq\nHTTPS REST API",
            fontsize=8.5, subfontsize=7.5)
rounded_box(ax, 11.5, 5.6, 2.0, 1.1, "#0E6655",
            "real AutoML\ndata (CSV)", "metrics_automl.csv\ndata/raw/",
            fontsize=8.5, subfontsize=7.5)
rounded_box(ax, 14.2, 5.6, 2.0, 1.1, "#0E6655",
            "Результаты\n(pkl + CSV)", "models/ · results/\nartifacts",
            fontsize=8.5, subfontsize=7.5)

# ── Легенда снизу ─────────────────────────────────────────────────────────
ax.add_patch(FancyBboxPatch((0.15, -0.05), 16.7, 0.62,
             boxstyle="round,pad=0.02", facecolor="white",
             edgecolor="#ccc", linewidth=1, zorder=5))
legend_items = [
    (0.6,  "#1F618D", "Offline-обучение"),
    (3.1,  "#117A65", "Online-инференс"),
    (5.6,  "#2874A6", "Frontend"),
    (7.9,  "#1A5276", "Backend"),
    (10.0, "#6C3483", "ML-модель"),
    (12.2, "#784212", "LLM-интеграция"),
    (14.5, "#717D7E", "Внешние системы"),
]
for cx, col, lbl in legend_items:
    ax.add_patch(plt.Rectangle((cx - 0.22, 0.14), 0.38, 0.26,
                 facecolor=col, zorder=6, linewidth=0))
    ax.text(cx + 0.28, 0.27, lbl, fontsize=8, va="center", color="#333", zorder=7)

plt.tight_layout(pad=0.3)
plt.savefig(OUT / "arch_flow.png", dpi=140, bbox_inches="tight",
            facecolor="#FAFAFA")
plt.close()
print("✓ arch_flow.png")

print(f"\nДиаграммы сохранены в: {OUT}/")
