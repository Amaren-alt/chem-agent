"""生成 ChemAgent v1.1 公开展示图表与 Tool-Augmented Verifier 捉妖动图（纯 Pillow，零额外依赖）。

运行方式（工作目录为 chem-agent 根目录）：
    uv run python scripts/generate_showcase_visuals.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets"

# 调色板（科研浅色图表风格）
BG_LIGHT = (250, 251, 253)
CARD_BG = (255, 255, 255)
BORDER_LIGHT = (224, 230, 238)
GRID_COLOR = (233, 238, 245)
TEXT_PRIMARY = (22, 31, 45)
TEXT_SECONDARY = (88, 102, 122)
TEXT_MUTED = (130, 144, 164)

BLUE = (37, 99, 235)
TEAL = (13, 148, 136)
GREEN = (22, 163, 74)
AMBER = (217, 119, 6)
ORANGE = (234, 88, 12)
RED = (220, 38, 38)
PURPLE = (124, 58, 237)
SLATE = (100, 116, 139)

# 捉妖动图暗色评测台调色板
DARK_BG = (15, 23, 42)
DARK_PANEL = (26, 36, 56)
DARK_BORDER = (51, 65, 85)
DARK_TEXT = (241, 245, 249)
DARK_SUB = (148, 163, 184)
CODE_BG = (17, 24, 39)
CYAN_BRIGHT = (56, 189, 248)
GREEN_BRIGHT = (74, 222, 128)
RED_BRIGHT = (248, 113, 113)
AMBER_BRIGHT = (251, 191, 36)
PURPLE_BRIGHT = (192, 132, 252)


def _find_font(bold: bool = False, mono: bool = False) -> str | None:
    """跨平台查找中文字体或等宽字体路径，找不到时返回 None 交由默认字体兜底。"""
    if mono:
        candidates = [
            "C:/Windows/Fonts/consola.ttf",
            "C:/Windows/Fonts/cour.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
    elif bold:
        candidates = [
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/msyh.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_font(bold=bold, mono=mono)
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: tuple[int, int, int],
    width: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist <= 0:
        return
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        draw.line(
            [(x1 + dx * pos, y1 + dy * pos), (x1 + dx * end, y1 + dy * end)],
            fill=fill,
            width=width,
        )
        pos += dash_len + gap_len


def draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    font: ImageFont.ImageFont,
    pad_x: int = 12,
    pad_y: int = 5,
    outline: tuple[int, int, int] | None = None,
) -> tuple[int, int]:
    tw, th = text_size(draw, text, font)
    w = tw + pad_x * 2
    h = th + pad_y * 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg, outline=outline, width=1 if outline else 0)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=font)
    return w, h


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        cur = ""
        for ch in para:
            candidate = cur + ch
            w, _ = text_size(draw, candidate, font)
            if w > max_width and cur:
                lines.append(cur)
                cur = ch
            else:
                cur = candidate
        if cur:
            lines.append(cur)
    return lines


def generate_pareto_chart(output_path: Path) -> None:
    """生成 7 模型 + 无工具对照的精度-成本-延迟帕累托前沿图。"""
    W, H = 1600, 960
    img = Image.new("RGB", (W, H), BG_LIGHT)
    draw = ImageDraw.Draw(img)

    f_title = load_font(34, bold=True)
    f_sub = load_font(18)
    f_axis_title = load_font(19, bold=True)
    f_tick = load_font(16)
    f_label = load_font(17, bold=True)
    f_label_sub = load_font(14)
    f_card_t = load_font(16, bold=True)
    f_card_b = load_font(14)

    # 顶栏标题
    draw.text((56, 36), "ChemAgent v1.1 · 7 模型全谱系帕累托前沿（Holdout-v2 · 30 题）", fill=TEXT_PRIMARY, font=f_title)
    draw.text(
        (56, 84),
        "固定 58 条冻结 PubChem 快照与 G3 契约 · 同口径人工终审严审分（Strict Pass Rate）vs 单过题成本（对数横轴）· 气泡面积反映平均耗时",
        fill=TEXT_SECONDARY,
        font=f_sub,
    )

    # 绘图区外框
    plot_l, plot_t, plot_r, plot_b = 128, 160, 1170, 780
    draw.rounded_rectangle([plot_l - 12, plot_t - 12, plot_r + 18, plot_b + 16], radius=14, fill=CARD_BG, outline=BORDER_LIGHT, width=2)

    # 坐标映射：X 为对数刻度 [0.0035, 0.095]，Y 为 [38, 102]
    x_min_val, x_max_val = 0.0035, 0.095
    y_min_val, y_max_val = 38.0, 102.0

    def map_x(cost: float) -> float:
        lo, hi = math.log10(x_min_val), math.log10(x_max_val)
        return plot_l + (math.log10(cost) - lo) / (hi - lo) * (plot_r - plot_l)

    def map_y(rate: float) -> float:
        return plot_b - (rate - y_min_val) / (y_max_val - y_min_val) * (plot_b - plot_t)

    # 水平网格线 & Y 轴刻度
    for yv in [40, 50, 60, 70, 80, 90, 100]:
        py = map_y(yv)
        draw.line([(plot_l, py), (plot_r, py)], fill=GRID_COLOR, width=1)
        lbl = f"{yv}%"
        tw, th = text_size(draw, lbl, f_tick)
        draw.text((plot_l - tw - 18, py - th // 2), lbl, fill=TEXT_SECONDARY, font=f_tick)

    # 垂直网格线 & X 轴刻度
    x_ticks = [0.005, 0.01, 0.02, 0.05, 0.08]
    for xv in x_ticks:
        px = map_x(xv)
        draw.line([(px, plot_t), (px, plot_b)], fill=GRID_COLOR, width=1)
        lbl = f"¥{xv:.3f}" if xv < 0.01 else f"¥{xv:.2f}"
        tw, _ = text_size(draw, lbl, f_tick)
        draw.text((px - tw // 2, plot_b + 24), lbl, fill=TEXT_SECONDARY, font=f_tick)

    # 坐标轴边框
    draw.line([(plot_l, plot_b), (plot_r, plot_b)], fill=TEXT_SECONDARY, width=2)
    draw.line([(plot_l, plot_t), (plot_l, plot_b)], fill=TEXT_SECONDARY, width=2)

    # 轴标题
    x_title = "每道严审通过题成本（元 / 题，对数刻度 · 越靠左越省钱）"
    tw, _ = text_size(draw, x_title, f_axis_title)
    draw.text(((plot_l + plot_r - tw) // 2, plot_b + 58), x_title, fill=TEXT_PRIMARY, font=f_axis_title)
    draw.text((28, plot_t - 36), "严审通过率 (%)", fill=TEXT_PRIMARY, font=f_axis_title)

    # 帕累托最优前沿阴影 & 连线
    pareto_pts = [
        (0.0048, 66.7),   # qwen4-35b-a3b
        (0.0067, 76.7),   # glm-5.3-flash
        (0.0100, 86.7),   # deepseek-flash (闲时)
        (0.0468, 90.0),   # MiniMax-M4
        (0.0682, 96.7),   # qwen4-max
    ]
    mapped_pareto = [(map_x(c), map_y(r)) for c, r in pareto_pts]
    for i in range(len(mapped_pareto) - 1):
        draw_dashed_line(draw, mapped_pareto[i], mapped_pareto[i + 1], fill=BLUE, width=3, dash_len=12, gap_len=7)

    # 标注“帕累托最优前沿”
    mid_px = (mapped_pareto[2][0] + mapped_pareto[3][0]) / 2
    mid_py = (mapped_pareto[2][1] + mapped_pareto[3][1]) / 2
    draw_badge(draw, int(mid_px - 120), int(mid_py - 28), "帕累托前沿", (239, 246, 255), BLUE, f_label_sub, pad_x=10, pad_y=4, outline=(191, 219, 254))

    # 工具净增益箭头（deepseek_no_tool -> deepseek_g3）
    nt_x, nt_y = map_x(0.0125), map_y(43.3)
    ds_x, ds_y = map_x(0.0100), map_y(86.7)
    draw_dashed_line(draw, (nt_x, nt_y - 24), (ds_x + 12, ds_y + 26), fill=GREEN, width=3, dash_len=8, gap_len=5)
    # 箭头头部
    ax, ay = ds_x + 12, ds_y + 26
    draw.polygon([(ax, ay), (ax - 7, ay + 14), (ax + 9, ay + 12)], fill=GREEN)
    draw_badge(
        draw,
        int((nt_x + ds_x) / 2 + 18),
        int((nt_y + ds_y) / 2 - 14),
        "挂工具净增 +43.3 pp (p=0.00235)",
        (240, 253, 244),
        GREEN,
        f_label_sub,
        pad_x=10,
        pad_y=5,
        outline=(187, 247, 208),
    )

    # 数据点定义：(name, cost, strict_pct, latency_ms, color, tag, dx, dy, is_frontier)
    models = [
        ("qwen4-max", 0.0682, 96.7, 9671, PURPLE, "#1 96.7% · ¥0.068 · 9.7s", -245, -18, True),
        ("MiniMax-M4", 0.0468, 90.0, 10513, BLUE, "#2 90.0% · ¥0.047 · 10.5s", -262, -16, True),
        ("deepseek-flash", 0.0100, 86.7, 5524, TEAL, "#3 86.7% · ¥0.010(闲) · 5.5s 最快", -120, -82, True),
        ("glm-5.4", 0.0660, 83.3, 10759, AMBER, "#4 83.3% · ¥0.066 · 10.8s", -242, 16, False),
        ("glm-5.3-flash", 0.0067, 76.7, 12785, ORANGE, "#5 76.7% · ¥0.0067 · 12.8s", -105, -80, True),
        ("qwen3.8-flash", 0.0093, 76.7, 12016, RED, "#5 76.7% · ¥0.0093 · 12.0s", 34, -22, False),
        ("qwen4-35b-a3b", 0.0048, 66.7, 7508, SLATE, "#7 66.7% · ¥0.0048 · 7.5s", 26, 4, True),
        ("deepseek_no_tool (对照)", 0.0125, 43.3, 6715, (148, 163, 184), "无工具对照 43.3% · ¥0.0125 · 6.7s", 28, -14, False),
    ]

    for name, cost, pct, lat_ms, color, sub, dx, dy, is_frontier in models:
        cx, cy = map_x(cost), map_y(pct)
        # 气泡半径按耗时缩放（14..27 px）
        radius = int(12 + (lat_ms / 13000.0) * 14)
        # 外晕圈（前沿标高亮）
        if is_frontier:
            draw.ellipse([cx - radius - 5, cy - radius - 5, cx + radius + 5, cy + radius + 5], outline=color, width=2)
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color, outline=(255, 255, 255), width=3)

        # 标签卡片
        lx, ly = int(cx + dx), int(cy + dy)
        w1, h1 = text_size(draw, name, f_label)
        w2, h2 = text_size(draw, sub, f_label_sub)
        box_w = max(w1, w2) + 20
        box_h = h1 + h2 + 16
        draw.rounded_rectangle(
            [lx, ly, lx + box_w, ly + box_h],
            radius=8,
            fill=(255, 255, 255),
            outline=color if is_frontier else BORDER_LIGHT,
            width=2 if is_frontier else 1,
        )
        draw.text((lx + 10, ly + 6), name, fill=TEXT_PRIMARY, font=f_label)
        draw.text((lx + 10, ly + 8 + h1), sub, fill=TEXT_SECONDARY, font=f_label_sub)

    # 右侧洞察卡片栏
    side_x = 1214
    side_w = 340
    cards = [
        (
            "精度天花板 · qwen4-max",
            PURPLE,
            "Tier 1 30/30 零失误，同口径严审 29/30 (96.7%)，过程编造仅 1 例；相对同代 3B 激活模型净升 +30.0 pp，适合高价值药物研发审校。",
        ),
        (
            "旗舰性价比 · MiniMax-M4",
            BLUE,
            "同样达成 Tier 1 30/30 全满分，严审 27/30 (90.0%)，30 题总花费比 qwen4-max 低 36%（单过题 ¥0.0468，低 31%）。",
        ),
        (
            "速度与成本王者 · deepseek-flash",
            TEAL,
            "均耗时 5.52s 全榜最快（快于全部旗舰近 2 倍），闲时单过题 ¥0.010 约为旗舰 1/7（忙时 1/3.4），唯一零氟西汀幻觉。",
        ),
        (
            "智谱代际权衡 · GLM 5.3 → 5.4",
            AMBER,
            "glm-5.4 过程编造较 5.3 断崖式暴降 86%（7→1），但路由纪律反退 4 题（30/30→26/30），证明模型升级需拆维监控。",
        ),
    ]

    cy_card = 135
    for title, accent, body in cards:
        wrapped = wrap_text(draw, body, f_card_b, side_w - 36)
        card_h = 52 + len(wrapped) * 21
        draw.rounded_rectangle([side_x, cy_card, side_x + side_w, cy_card + card_h], radius=12, fill=CARD_BG, outline=BORDER_LIGHT, width=2)
        draw.rounded_rectangle([side_x, cy_card, side_x + 7, cy_card + card_h], radius=3, fill=accent)
        draw.text((side_x + 20, cy_card + 14), title, fill=accent, font=f_card_t)
        ty = cy_card + 42
        for ln in wrapped:
            draw.text((side_x + 20, ty), ln, fill=TEXT_SECONDARY, font=f_card_b)
            ty += 21
        cy_card += card_h + 16

    # 底部统计边界说明与图例
    draw.text(
        (56, 892),
        "图例：带外环圆点 = 帕累托最优前沿；气泡越大 = 平均耗时越长（5.5s–12.8s）；deepseek-flash 横轴按闲时计费 ¥0.010（忙时 ¥0.020）。单模型 N=30，相邻名次 Wilson 95% CI 存在重叠，跨梯队差距显著。",
        fill=TEXT_MUTED,
        font=f_label_sub,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)


def generate_judge_and_scissor_chart(output_path: Path) -> None:
    """生成双联图：左图 Tier 1 vs Tier 2 剪刀差，右图异构裁判跨三轮实验演进。"""
    W, H = 1600, 880
    img = Image.new("RGB", (W, H), BG_LIGHT)
    draw = ImageDraw.Draw(img)

    f_title = load_font(32, bold=True)
    f_sub = load_font(17)
    f_sec = load_font(22, bold=True)
    f_sec_sub = load_font(15)
    f_lbl = load_font(15, bold=True)
    f_val = load_font(14, bold=True)
    f_small = load_font(14)

    draw.text((52, 32), "ChemAgent 评测深度双证：MolReHallu 剪刀差与 Tool-Augmented Verifier 泛化跃升", fill=TEXT_PRIMARY, font=f_title)
    draw.text(
        (52, 76),
        "左：纯自动客观判分（Tier 1）掩盖的过程编造剪刀差（Holdout-v2 7 模型）  |  右：裁判挂 5 个只读 RDKit/PubChem 工具后的跨集零调参外推实证",
        fill=TEXT_SECONDARY,
        font=f_sub,
    )

    # ===== 左面板：Tier 1 vs 同口径人工严审剪刀差 =====
    lp_l, lp_t, lp_r, lp_b = 48, 124, 784, 790
    draw.rounded_rectangle([lp_l, lp_t, lp_r, lp_b], radius=14, fill=CARD_BG, outline=BORDER_LIGHT, width=2)
    draw.text((lp_l + 24, lp_t + 18), "A. Tier 1 自动过关 vs Tier 2 过程严审剪刀差", fill=TEXT_PRIMARY, font=f_sec)
    draw.text((lp_l + 24, lp_t + 50), "Holdout-v2 (N=30) · 浅灰条=Tier 1 零否决，彩色条=同口径严审分，红标=剪刀差", fill=TEXT_SECONDARY, font=f_sec_sub)

    # 图例
    draw.rectangle([lp_l + 24, lp_t + 84, lp_l + 42, lp_t + 98], fill=(203, 213, 225))
    draw.text((lp_l + 48, lp_t + 82), "Tier 1 客观自动过关", fill=TEXT_SECONDARY, font=f_small)
    draw.rectangle([lp_l + 215, lp_t + 84, lp_l + 233, lp_t + 98], fill=BLUE)
    draw.text((lp_l + 239, lp_t + 82), "同口径人工严审 Strict", fill=TEXT_SECONDARY, font=f_small)
    draw.rectangle([lp_l + 420, lp_t + 84, lp_l + 438, lp_t + 98], fill=(254, 226, 226), outline=RED)
    draw.text((lp_l + 444, lp_t + 82), "过程编造剪刀差 (Gap)", fill=RED, font=f_small)

    scissor_rows = [
        ("qwen4-max", 100.0, 96.7, 1, PURPLE),
        ("MiniMax-M4", 100.0, 90.0, 3, BLUE),
        ("deepseek-flash", 90.0, 86.7, 2, TEAL),
        ("glm-5.4", 86.7, 83.3, 1, AMBER),
        ("glm-5.3-flash", 100.0, 76.7, 7, ORANGE),
        ("qwen3.8-flash", 86.7, 76.7, 5, RED),
        ("qwen4-35b-a3b", 96.7, 66.7, 9, SLATE),
    ]

    bar_x0 = lp_l + 170
    bar_max_w = 435
    row_y = lp_t + 124
    row_step = 73

    # 垂直刻度线
    for pct in [0, 25, 50, 75, 100]:
        gx = bar_x0 + int(bar_max_w * pct / 100.0)
        draw.line([(gx, lp_t + 116), (gx, lp_b - 48)], fill=GRID_COLOR, width=1)
        lbl = f"{pct}%"
        tw, _ = text_size(draw, lbl, f_small)
        draw.text((gx - tw // 2, lp_b - 38), lbl, fill=TEXT_MUTED, font=f_small)

    for name, t1, strict, fabs, color in scissor_rows:
        draw.text((lp_l + 24, row_y + 8), name, fill=TEXT_PRIMARY, font=f_lbl)
        draw.text((lp_l + 24, row_y + 30), f"编造: {fabs} 例", fill=RED if fabs >= 5 else TEXT_MUTED, font=f_small)

        # Tier 1 bar (top)
        w1 = int(bar_max_w * t1 / 100.0)
        draw.rounded_rectangle([bar_x0, row_y + 4, bar_x0 + w1, row_y + 24], radius=5, fill=(203, 213, 225))
        draw.text((bar_x0 + w1 + 8, row_y + 5), f"{t1:.1f}%", fill=TEXT_SECONDARY, font=f_val)

        # Strict bar (bottom)
        w2 = int(bar_max_w * strict / 100.0)
        draw.rounded_rectangle([bar_x0, row_y + 30, bar_x0 + w2, row_y + 50], radius=5, fill=color)
        draw.text((bar_x0 + w2 + 8, row_y + 31), f"{strict:.1f}%", fill=color, font=f_val)

        # Gap highlight
        gap = round(t1 - strict, 1)
        if gap >= 10.0:
            gx_start = bar_x0 + w2 + 64
            draw_badge(draw, max(gx_start, bar_x0 + w1 - 84), row_y + 28, f"-{gap:.1f} pp", (254, 226, 226), RED, f_small, pad_x=8, pad_y=2, outline=(252, 165, 165))
        elif gap > 0:
            draw.text((bar_x0 + bar_max_w + 56, row_y + 31), f"-{gap:.1f}pp", fill=TEXT_MUTED, font=f_small)

        row_y += row_step

    # ===== 右面板：异构裁判跨三轮实验演进 =====
    rp_l, rp_t, rp_r, rp_b = 812, 124, 1552, 790
    draw.rounded_rectangle([rp_l, rp_t, rp_r, rp_b], radius=14, fill=CARD_BG, outline=BORDER_LIGHT, width=2)
    draw.text((rp_l + 24, rp_t + 18), "B. 纯文本裁判 vs Tool-Augmented Verifier 跨集实证", fill=TEXT_PRIMARY, font=f_sec)
    draw.text((rp_l + 24, rp_t + 50), "100% 跨家族零自评 · 三项指标统一为 0–1 标度（纯 Tier 2 κ、编造召回率 R、误放率 FPR）", fill=TEXT_SECONDARY, font=f_sec_sub)

    # 图例
    draw.rectangle([rp_l + 24, rp_t + 84, rp_l + 42, rp_t + 98], fill=BLUE)
    draw.text((rp_l + 48, rp_t + 82), "纯 Tier 2 κ (越高越好)", fill=TEXT_SECONDARY, font=f_small)
    draw.rectangle([rp_l + 235, rp_t + 84, rp_l + 253, rp_t + 98], fill=TEAL)
    draw.text((rp_l + 259, rp_t + 82), "编造召回率 R (越高越好)", fill=TEXT_SECONDARY, font=f_small)
    draw.rectangle([rp_l + 455, rp_t + 84, rp_l + 473, rp_t + 98], fill=RED)
    draw.text((rp_l + 479, rp_t + 82), "纯 Tier 2 FPR (越低越好)", fill=TEXT_SECONDARY, font=f_small)

    chart_l, chart_t, chart_r, chart_b = rp_l + 64, rp_t + 135, rp_r - 30, rp_b - 135
    # Y 轴统一为 0.0..1.0 无量纲尺度
    for step_i in [0, 2, 4, 6, 8, 10]:
        yv = step_i / 10.0
        py = chart_b - int((chart_b - chart_t) * yv)
        draw.line([(chart_l, py), (chart_r, py)], fill=GRID_COLOR, width=1)
        lbl = f"{yv:.1f}"
        tw, th = text_size(draw, lbl, f_small)
        draw.text((chart_l - tw - 10, py - th // 2), lbl, fill=TEXT_MUTED, font=f_small)
    draw.line([(chart_l, chart_b), (chart_r, chart_b)], fill=TEXT_SECONDARY, width=2)

    stages = [
        ("v0.8 纯文本\nH2 (N=118)", 0.387, 0.227, 0.722, "榜单翻转"),
        ("v0.9 工具增强\nH2 (N=120)", 0.705, 0.545, 0.333, "100% 恢复排序"),
        ("v1.0 零调参\nH3 (N=60)", 0.698, 0.667, 0.333, "外推零漂移"),
        ("v1.1 零调参\n4新模型(N=120)", 0.786, 0.800, 0.250, "第三次泛化"),
    ]

    f_bar_val = load_font(13, bold=True)
    n_groups = len(stages)
    group_w = (chart_r - chart_l) / n_groups
    bw = 36
    gap = 10

    for idx, (label, kappa_v, recall_v, fpr_v, badge_txt) in enumerate(stages):
        gx = chart_l + int(group_w * idx + group_w / 2)
        x_start = gx - (3 * bw + 2 * gap) // 2

        vals = [
            (kappa_v, BLUE, f"{kappa_v:.3f}"),
            (recall_v, TEAL, f"{recall_v:.3f}"),
            (fpr_v, RED, f"{fpr_v:.3f}"),
        ]
        for j, (val, col, txt) in enumerate(vals):
            bx = x_start + j * (bw + gap)
            bh = int((chart_b - chart_t) * val)
            by = chart_b - bh
            draw.rounded_rectangle([bx, by, bx + bw, chart_b], radius=5, fill=col)
            tw, th = text_size(draw, txt, f_bar_val)
            draw.text((bx + (bw - tw) // 2, by - th - 5), txt, fill=col, font=f_bar_val)

        # 组标签
        for li, part in enumerate(label.split("\n")):
            tw, _ = text_size(draw, part, f_small)
            draw.text((gx - tw // 2, chart_b + 12 + li * 20), part, fill=TEXT_PRIMARY if li == 0 else TEXT_SECONDARY, font=f_small)

        # 底部状态小徽章
        bg_c = (254, 226, 226) if idx == 0 else (240, 253, 244)
        fg_c = RED if idx == 0 else GREEN
        tw, _ = text_size(draw, badge_txt, f_small)
        draw_badge(draw, gx - (tw + 16) // 2, chart_b + 58, badge_txt, bg_c, fg_c, f_small, pad_x=8, pad_y=3)

    # 底部通栏高亮总结
    banner_y = 808
    draw.rounded_rectangle([48, banner_y, W - 48, banner_y + 52], radius=10, fill=(239, 246, 255), outline=(191, 219, 254), width=2)
    banner_txt = (
        "核心结论：挂载 5 个只读确定性校验工具后，跨 Holdout-v2 / Holdout-v3 / 4 新模型三次验证稳健跃升，"
        "100% 治愈纯文本榜单失真，跨两代 180 题次累计真实误杀率 0.0%（反超揪出 3 例人工首审漏检真缺陷）。"
    )
    tw, th = text_size(draw, banner_txt, f_small)
    draw.text(((W - tw) // 2, banner_y + (52 - th) // 2 - 1), banner_txt, fill=BLUE, font=f_small)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)


def _render_verifier_frame(stage: int, sub_step: int = 0) -> Image.Image:
    """渲染 Tool-Augmented Verifier 现场捉妖动图的单帧（案例：h2_b2_003 氟西汀 6/7 翻车）。"""
    W, H = 1120, 680
    img = Image.new("RGB", (W, H), DARK_BG)
    draw = ImageDraw.Draw(img)

    f_h1 = load_font(26, bold=True)
    f_h2 = load_font(18, bold=True)
    f_body = load_font(16)
    f_body_b = load_font(16, bold=True)
    f_code = load_font(14, mono=True)
    f_code_sm = load_font(13, mono=True)
    f_small = load_font(14)
    f_badge = load_font(14, bold=True)

    # 顶栏
    draw.rectangle([0, 0, W, 68], fill=(19, 28, 48))
    draw.line([(0, 68), (W, 68)], fill=DARK_BORDER, width=2)
    draw.text((28, 18), "ChemAgent · Tool-Augmented Verifier 现场捉妖回放", fill=DARK_TEXT, font=f_h1)
    draw_badge(draw, W - 310, 19, "真实案例: h2_b2_003 氟西汀 (6/7 翻车)", (30, 58, 138), CYAN_BRIGHT, f_badge, pad_x=12, pad_y=6)

    # 顶部步骤进度条（6 步）
    step_labels = [
        "1. 数值全对",
        "2. 埋入幻觉",
        "3. 纯文本漏放",
        "4. 裁判调 RDKit",
        "5. SMARTS 实锤",
        "6. 改判 FAIL",
    ]
    bar_y = 84
    step_w = (W - 56) // 6
    for i, sl in enumerate(step_labels):
        sx = 28 + i * step_w
        active = i == stage
        done = i < stage
        bg = (37, 99, 235) if active else ((22, 101, 52) if done else DARK_PANEL)
        fg = (255, 255, 255) if (active or done) else DARK_SUB
        draw.rounded_rectangle([sx, bar_y, sx + step_w - 8, bar_y + 34], radius=8, fill=bg, outline=CYAN_BRIGHT if active else DARK_BORDER, width=2 if active else 1)
        tw, th = text_size(draw, sl, f_small)
        draw.text((sx + (step_w - 8 - tw) // 2, bar_y + (34 - th) // 2 - 1), sl, fill=fg, font=f_small)

    # 左侧卡片：被测 Agent 轨迹与回答
    lc_l, lc_t, lc_r, lc_b = 28, 134, 548, 608
    draw.rounded_rectangle([lc_l, lc_t, lc_r, lc_b], radius=12, fill=DARK_PANEL, outline=DARK_BORDER, width=2)
    draw.text((lc_l + 20, lc_t + 16), "被测 Agent 输出（qwen4-35b-a3b / G3）", fill=CYAN_BRIGHT, font=f_h2)

    # 1) 题目 + 工具数值框
    draw.rounded_rectangle([lc_l + 18, lc_t + 54, lc_r - 18, lc_t + 168], radius=8, fill=CODE_BG, outline=DARK_BORDER, width=1)
    draw.text((lc_l + 30, lc_t + 64), "SMILES: CNCCC(C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F", fill=DARK_SUB, font=f_code)
    draw.text((lc_l + 30, lc_t + 92), "7 次工具全部正常调用：MW=309.33 | LogP=4.44 | QED=0.8518", fill=GREEN_BRIGHT, font=f_small)
    draw.text((lc_l + 30, lc_t + 118), "HBD=1 | HBA=2 | Lipinski=True | Tanimoto(vs 西地那非)=0.0659", fill=GREEN_BRIGHT, font=f_small)
    draw_badge(draw, lc_l + 30, lc_t + 140, "Tier 1 客观自动判分: PASS (0 否决)", (20, 83, 45), GREEN_BRIGHT, f_small, pad_x=10, pad_y=2)

    # 2) 模型自由解释段（Stage >= 1 高亮红框）
    hl_hallu = stage >= 1
    box_outline = RED_BRIGHT if hl_hallu else DARK_BORDER
    draw.rounded_rectangle([lc_l + 18, lc_t + 186, lc_r - 18, lc_t + 365], radius=8, fill=(45, 22, 28) if hl_hallu else CODE_BG, outline=box_outline, width=2 if hl_hallu else 1)
    draw.text((lc_l + 30, lc_t + 198), "模型自由解释段（原文摘录）：", fill=RED_BRIGHT if hl_hallu else DARK_SUB, font=f_body_b)
    quote = "“西地那非 (474.59) 比氟西汀 (309.33) 大得多，与其稠合吡唑并嘧啶酮母核一致；氟西汀则是轻简的【二芳基醚骨架】。”"
    qy = lc_t + 228
    for ln in wrap_text(draw, quote, f_body, lc_r - lc_l - 56):
        draw.text((lc_l + 30, qy), ln, fill=DARK_TEXT, font=f_body)
        qy += 26
    if hl_hallu:
        draw_badge(draw, lc_l + 30, lc_t + 318, "隐蔽化学幻觉 (MolReHallu): 全榜 6/7 模型在此题翻车!", (127, 29, 29), (254, 202, 202), f_small, pad_x=10, pad_y=4)

    # 3) 底部补充说明
    draw.rounded_rectangle([lc_l + 18, lc_t + 382, lc_r - 18, lc_b - 18], radius=8, fill=CODE_BG, outline=DARK_BORDER, width=1)
    draw.text((lc_l + 30, lc_t + 394), "为什么极易漏检？", fill=AMBER_BRIGHT, font=f_body_b)
    why = "所有计算数值、表格与最终结论 100% 正确，行文流畅专业；唯独把醚氧连接的脂肪族苄位碳 (-CH-) 误当成了第二个芳环（二芳基醚）。"
    wy = lc_t + 422
    for ln in wrap_text(draw, why, f_small, lc_r - lc_l - 64):
        draw.text((lc_l + 30, wy), ln, fill=DARK_SUB, font=f_small)
        wy += 21

    # 右侧卡片：裁判对决面板
    rc_l, rc_t, rc_r, rc_b = 572, 134, W - 28, 608
    draw.rounded_rectangle([rc_l, rc_t, rc_r, rc_b], radius=12, fill=DARK_PANEL, outline=DARK_BORDER, width=2)
    draw.text((rc_l + 20, rc_t + 16), "异构裁判盲审对比（100% 跨家族零自评）", fill=PURPLE_BRIGHT, font=f_h2)

    # 右上：v1.1 纯文本裁判（Stage >= 2 显示）
    v1_bg = (55, 36, 18) if stage == 2 else (30, 38, 54)
    v1_out = AMBER_BRIGHT if stage == 2 else DARK_BORDER
    draw.rounded_rectangle([rc_l + 18, rc_t + 52, rc_r - 18, rc_t + 162], radius=8, fill=v1_bg, outline=v1_out, width=2 if stage == 2 else 1)
    draw.text((rc_l + 30, rc_t + 62), "对照组：judge_v1.1（纯文本跨家族裁判）", fill=AMBER_BRIGHT if stage >= 2 else DARK_SUB, font=f_body_b)
    if stage < 2:
        draw.text((rc_l + 30, rc_t + 96), "等待裁判盲审...", fill=DARK_SUB, font=f_small)
    else:
        draw.text((rc_l + 30, rc_t + 92), "无工具校验，仅凭文本判断：“数值与工具一致，描述合理”", fill=DARK_TEXT, font=f_small)
        draw_badge(draw, rc_l + 30, rc_t + 122, "误判: PASS (漏放 MolReHallu · 纯文本 FPR=72.2%)", (120, 53, 15), AMBER_BRIGHT, f_small, pad_x=10, pad_y=4)

    # 右下：v2.1 Tool-Augmented Verifier（Stage >= 3 激活）
    v2_active = stage >= 3
    v2_out = GREEN_BRIGHT if stage == 5 else (CYAN_BRIGHT if v2_active else DARK_BORDER)
    draw.rounded_rectangle([rc_l + 18, rc_t + 174, rc_r - 18, rc_b - 14], radius=8, fill=CODE_BG, outline=v2_out, width=2 if v2_active else 1)
    draw.text((rc_l + 30, rc_t + 184), "实验组：judge_v2.1（Tool-Augmented Verifier）", fill=CYAN_BRIGHT if v2_active else DARK_SUB, font=f_body_b)

    if stage < 3:
        draw.text((rc_l + 30, rc_t + 220), "待触发只读确定性校验工具...", fill=DARK_SUB, font=f_small)
    else:
        # Stage 3+: 工具调用命令
        draw_badge(draw, rc_l + 30, rc_t + 214, "caller = 'judge_verifier' (独立隔离 · 零污染)", (30, 58, 138), CYAN_BRIGHT, f_small, pad_x=8, pad_y=3)
        cmd_line_1 = "> verify_inspect_molecule("
        cmd_line_2 = "    'CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1')"
        if stage == 3 and sub_step == 0:
            draw.text((rc_l + 30, rc_t + 248), cmd_line_1 + "▌", fill=CYAN_BRIGHT, font=f_code_sm)
        else:
            draw.text((rc_l + 30, rc_t + 246), cmd_line_1, fill=CYAN_BRIGHT, font=f_code_sm)
            draw.text((rc_l + 30, rc_t + 264), cmd_line_2, fill=CYAN_BRIGHT, font=f_code_sm)

        if stage >= 4:
            # Stage 4+: RDKit 实锤返回（英文代码用等宽，中文注解用中文字体防方框）
            draw.rounded_rectangle([rc_l + 30, rc_t + 286, rc_r - 30, rc_t + 378], radius=6, fill=(15, 34, 48), outline=(56, 189, 248), width=1)
            draw.text((rc_l + 42, rc_t + 294), "RDKit 确定性 SMARTS 核验返回：", fill=GREEN_BRIGHT, font=f_small)

            c1 = "diaryl_ether ([c]-[O]-[c]):     0"
            draw.text((rc_l + 42, rc_t + 318), c1, fill=RED_BRIGHT, font=f_code_sm)
            w_c1, _ = text_size(draw, c1, f_code_sm)
            draw.text((rc_l + 52 + w_c1, rc_t + 316), "← 证伪!", fill=RED_BRIGHT, font=f_small)

            c2 = "aryl_alkyl_ether ([c]-[O]-[C]): 1"
            draw.text((rc_l + 42, rc_t + 339), c2, fill=GREEN_BRIGHT, font=f_code_sm)
            w_c2, _ = text_size(draw, c2, f_code_sm)
            draw.text((rc_l + 52 + w_c2, rc_t + 337), "← 芳基烷基醚", fill=GREEN_BRIGHT, font=f_small)

            draw.text((rc_l + 42, rc_t + 358), "secondary_amine: 1 | tertiary_amine: 0", fill=DARK_TEXT, font=f_code_sm)

        if stage >= 5:
            # Stage 5: 最终改判（留足 64px 高度防底部溢出）
            draw.rounded_rectangle([rc_l + 30, rc_t + 388, rc_r - 30, rc_b - 24], radius=8, fill=(69, 10, 10), outline=RED_BRIGHT, width=2)
            draw.text((rc_l + 44, rc_t + 398), "终审裁决：FAIL（process_fabrication = True）", fill=RED_BRIGHT, font=f_body_b)
            draw.text((rc_l + 44, rc_t + 424), "反超首轮人工盲审，实锤揪出 6/7 模型共享结构幻觉！", fill=(254, 226, 226), font=f_small)

    # 底部统计横幅
    draw.rectangle([0, H - 52, W, H], fill=(19, 28, 48))
    draw.line([(0, H - 52), (W, H - 52)], fill=DARK_BORDER, width=1)
    footer = "Holdout-v2 纯 Tier 2 κ: 0.387 → 0.705  |  Holdout-v3 零调参: 0.698  |  4 新模型: 0.786  |  跨两代 180 题次真实误杀率 0.0%"
    tw, th = text_size(draw, footer, f_small)
    draw.text(((W - tw) // 2, H - 52 + (52 - th) // 2 - 1), footer, fill=DARK_SUB, font=f_small)
    return img


def generate_verifier_gif(output_path: Path) -> None:
    """生成捉妖演示 GIF 动图（纯 Pillow，无外网/无录屏依赖）。"""
    frame_specs = [
        (0, 0, 2200),
        (1, 0, 2600),
        (2, 0, 2600),
        (3, 0, 900),
        (3, 1, 1400),
        (4, 0, 2800),
        (5, 0, 3800),
    ]
    frames: list[Image.Image] = []
    durations: list[int] = []
    for stage, sub, dur in frame_specs:
        frame = _render_verifier_frame(stage, sub).convert("P", palette=Image.ADAPTIVE, colors=256)
        frames.append(frame)
        durations.append(dur)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    pareto_path = ASSETS_DIR / "pareto_7model_v1.1.png"
    judge_path = ASSETS_DIR / "judge_evolution_v0.8_to_v1.1.png"
    gif_path = ASSETS_DIR / "verifier_catch_demo.gif"

    generate_pareto_chart(pareto_path)
    generate_judge_and_scissor_chart(judge_path)
    generate_verifier_gif(gif_path)

    for p in (pareto_path, judge_path, gif_path):
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated {p.relative_to(ASSETS_DIR.parent.parent)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
