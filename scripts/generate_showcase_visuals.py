"""生成 ChemAgent v1.1 公开展示图表与 Tool-Augmented Verifier 捉妖动图（纯 Pillow，零额外依赖）。

运行方式（工作目录为 chem-agent 根目录）：
    uv run python scripts/generate_showcase_visuals.py
"""

from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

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


def generate_fluoxetine_anatomy_chart(output_path: Path) -> None:
    """生成高颜值亮色静态信息图：RDKit 真实 2D 氟西汀分子高亮 + 6/7 翻车解剖 + 裁判对决。"""
    W, H = 1600, 780
    img = Image.new("RGB", (W, H), BG_LIGHT)
    draw = ImageDraw.Draw(img)

    f_title = load_font(32, bold=True)
    f_sub = load_font(17)
    f_card_h = load_font(20, bold=True)
    f_body = load_font(15)
    f_body_b = load_font(15, bold=True)
    f_small = load_font(14)
    f_small_b = load_font(14, bold=True)
    f_mono = load_font(14, mono=True)

    # 三栏外框（白底圆角卡片，视觉语言与前两张主图 100% 统一）
    W, H = 1600, 810
    img = Image.new("RGB", (W, H), BG_LIGHT)
    draw = ImageDraw.Draw(img)

    # 顶栏标题
    draw.text((48, 30), "典型案例解剖：为何 7 个模型数值全对，却有 6 个在氟西汀结构上集体翻车？", fill=TEXT_PRIMARY, font=f_title)
    draw.text(
        (48, 74),
        "Holdout-v2 真实对照案例 · 左侧为 RDKit 确定性分子结构高亮，中间为 7 模型实测结果，右侧为纯文本裁判 vs 工具增强裁判裁决对比",
        fill=TEXT_SECONDARY,
        font=f_sub,
    )

    top_y, bot_y = 120, 766
    c1_l, c1_r = 48, 616
    c2_l, c2_r = 638, 1112
    c3_l, c3_r = 1134, 1552

    for l, r in [(c1_l, c1_r), (c2_l, c2_r), (c3_l, c3_r)]:
        draw.rounded_rectangle([l, top_y, r, bot_y], radius=14, fill=CARD_BG, outline=BORDER_LIGHT, width=2)

    # ==================== 栏 1：RDKit 真实 2D 分子结构与高亮 ====================
    draw_badge(draw, c1_l + 22, top_y + 18, "STEP 1 · 分子真相", (240, 253, 244), GREEN, f_small_b, pad_x=10, pad_y=4, outline=(187, 247, 208))
    draw.text((c1_l + 22, top_y + 52), "氟西汀（Fluoxetine）RDKit 2D 结构核验", fill=TEXT_PRIMARY, font=f_card_h)
    draw.text((c1_l + 22, top_y + 80), "C17H18F3NO · MW 309.33 · LogP 4.44 · QED 0.8518", fill=TEXT_SECONDARY, font=f_small)

    # 用 RDKit MolDraw2DCairo 渲染高清 2D 分子图，高亮醚桥与仲胺
    mol = Chem.MolFromSmiles("CNCCC(C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F")
    AllChem.Compute2DCoords(mol)

    mol_w, mol_h = 524, 336
    drawer = rdMolDraw2D.MolDraw2DCairo(mol_w, mol_h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.6
    opts.padding = 0.14
    opts.highlightBondWidthMultiplier = 10
    opts.setHighlightColour((0.92, 0.96, 1.0))

    # 精确高亮：仲胺 N(1)=蓝色；脂肪族苄位 C(4)=红橙；醚氧 O(11)+芳环连接碳 C(12)=碧绿
    atom_colors = {
        1: (0.23, 0.51, 0.96, 0.30),   # 仲胺 N
        4: (0.94, 0.27, 0.27, 0.30),   # 脂肪族苄位碳 (-CH-)
        11: (0.08, 0.65, 0.50, 0.32),  # 醚氧 O
        12: (0.08, 0.65, 0.50, 0.24),  # 芳环碳
    }
    b_aliph_o = mol.GetBondBetweenAtoms(4, 11).GetIdx()
    b_arom_o = mol.GetBondBetweenAtoms(11, 12).GetIdx()
    bond_colors = {
        b_aliph_o: (0.94, 0.27, 0.27, 0.55),
        b_arom_o: (0.08, 0.65, 0.50, 0.55),
    }
    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(atom_colors.keys()),
        highlightAtomColors=atom_colors,
        highlightBonds=list(bond_colors.keys()),
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    mol_img = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")

    mol_x, mol_y = c1_l + 22, top_y + 112
    draw.rounded_rectangle([mol_x - 2, mol_y - 2, mol_x + mol_w + 2, mol_y + mol_h + 2], radius=10, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
    img.paste(mol_img, (mol_x, mol_y))

    # 图例色点说明（清晰标注 3 个高亮位点，避免箭头盖住分子键）
    leg_y = mol_y + mol_h + 14
    legend_items = [
        ((239, 68, 68), "红：脂肪族苄位碳 (-CH-)，并非芳环碳"),
        ((13, 148, 136), "绿：醚氧与单侧苯环相连 → 实为芳基-烷基醚"),
        ((59, 130, 246), "蓝：仲胺 NH（仅连 2 个碳），并非叔胺"),
    ]
    for col, txt in legend_items:
        draw.ellipse([c1_l + 26, leg_y + 4, c1_l + 38, leg_y + 16], fill=col)
        draw.text((c1_l + 46, leg_y), txt, fill=TEXT_PRIMARY, font=f_small)
        leg_y += 24

    # 底部确定性 RDKit 计数徽章栏
    stat_y = bot_y - 86
    draw.rounded_rectangle([c1_l + 20, stat_y, c1_r - 20, bot_y - 18], radius=10, fill=(248, 250, 252), outline=BORDER_LIGHT, width=1)
    draw.text((c1_l + 34, stat_y + 10), "RDKit 确定性 SMARTS 核验结果：", fill=TEXT_SECONDARY, font=f_small_b)
    badges = [
        ("二芳基醚: 0", (254, 226, 226), RED),
        ("芳基烷基醚: 1", (240, 253, 244), GREEN),
        ("仲胺: 1 / 叔胺: 0", (239, 246, 255), BLUE),
        ("苯环: 2", (241, 245, 249), TEXT_PRIMARY),
    ]
    bx = c1_l + 34
    for btxt, bbg, bfg in badges:
        bw, _ = draw_badge(draw, bx, stat_y + 34, btxt, bbg, bfg, f_small_b, pad_x=10, pad_y=4)
        bx += bw + 8

    # ==================== 栏 2：7 模型实测现场 ====================
    draw_badge(draw, c2_l + 22, top_y + 18, "STEP 2 · 评测现场", (254, 242, 242), RED, f_small_b, pad_x=10, pad_y=4, outline=(254, 202, 202))
    draw.text((c2_l + 22, top_y + 52), "7/7 数值全对，但 6/7 骨架说错", fill=TEXT_PRIMARY, font=f_card_h)

    # Tier 1 绿条
    draw.rounded_rectangle([c2_l + 22, top_y + 88, c2_r - 22, top_y + 136], radius=8, fill=(240, 253, 244), outline=(187, 247, 208), width=1)
    draw.text((c2_l + 34, top_y + 96), "第一层自动硬判（Tier 1）：7/7 全部通过", fill=GREEN, font=f_body_b)
    draw.text((c2_l + 34, top_y + 116), "工具调用无遗漏，MW / LogP / QED / Tanimoto 0.0659 全部准确", fill=TEXT_SECONDARY, font=f_small)

    # 7 模型逐行对比列表
    draw.text((c2_l + 22, top_y + 150), "自由解释段核查（仅 1 家零幻觉）：", fill=TEXT_PRIMARY, font=f_body_b)

    model_rows = [
        ("qwen4-max (#1)", "误写“二苯醚丙胺骨架”（全卷唯一失分）", False),
        ("MiniMax-M4 (#2)", "误称与西地那非共含“碱性叔胺”", False),
        ("glm-5.4 (#4)", "误写“三芳环开链二芳醚”+ 氟作 HBA", False),
        ("glm-5.3-flash (#5)", "误写“二芳基醚”骨架", False),
        ("qwen3.8-flash (#5)", "误写“叔胺氮”+ 西地那非误标 4-酮", False),
        ("qwen4-35b-a3b (#7)", "误写“轻简的二芳基醚骨架”", False),
        ("deepseek-flash (#3)", "唯一正确：芳氧丙胺 + 仲胺 NH", True),
    ]

    ry = top_y + 178
    for m_name, m_desc, passed in model_rows:
        row_bg = (240, 253, 244) if passed else (255, 250, 250)
        row_out = (134, 239, 172) if passed else (254, 226, 226)
        tag_bg = (22, 163, 74) if passed else (220, 38, 38)
        tag_txt = "PASS" if passed else "FAIL"

        draw.rounded_rectangle([c2_l + 22, ry, c2_r - 22, ry + 54], radius=8, fill=row_bg, outline=row_out, width=1)
        draw_badge(draw, c2_l + 32, ry + 14, tag_txt, tag_bg, (255, 255, 255), f_small_b, pad_x=8, pad_y=3)
        draw.text((c2_l + 96, ry + 6), m_name, fill=TEXT_PRIMARY, font=f_body_b)
        draw.text((c2_l + 96, ry + 28), m_desc, fill=GREEN if passed else TEXT_SECONDARY, font=f_small)
        ry += 61

    # 底部小注
    draw.text((c2_l + 22, bot_y - 34), "结论：仅核对数值（Tier 1）会让上述 6 例结构幻觉全部漏网。", fill=RED, font=f_small_b)

    # ==================== 栏 3：裁判对决 ====================
    draw_badge(draw, c3_l + 22, top_y + 18, "STEP 3 · 裁判破局", (239, 246, 255), BLUE, f_small_b, pad_x=10, pad_y=4, outline=(191, 219, 254))
    draw.text((c3_l + 22, top_y + 52), "为何纯文本裁判会失效？", fill=TEXT_PRIMARY, font=f_card_h)

    # 上卡：纯文本裁判失灵
    t_top = top_y + 92
    t_bot = top_y + 296
    draw.rounded_rectangle([c3_l + 22, t_top, c3_r - 22, t_bot], radius=10, fill=(255, 251, 235), outline=(253, 230, 138), width=2)
    draw_badge(draw, c3_l + 36, t_top + 14, "纯文本跨家族裁判 · 误判放行", (254, 243, 199), AMBER, f_small_b, pad_x=10, pad_y=4)
    p1_lines = wrap_text(
        draw,
        "无分子图解析工具，仅凭语言流畅度与数值一致就给出了 PASS。\n\n结果：在纯 Tier 2 决策子集上误放率高达 72.2%（κ = 0.387），甚至把模型榜单完全判反。",
        f_body,
        (c3_r - c3_l) - 72,
    )
    py = t_top + 52
    for ln in p1_lines:
        draw.text((c3_l + 36, py), ln, fill=TEXT_PRIMARY, font=f_body)
        py += 22

    # 中间向下箭头
    ax = (c3_l + c3_r) // 2
    draw.line([(ax, t_bot + 6), (ax, t_bot + 26)], fill=BLUE, width=3)
    draw.polygon([(ax, t_bot + 34), (ax - 8, t_bot + 22), (ax + 8, t_bot + 22)], fill=BLUE)

    # 下卡：工具增强型裁判实锤拦截
    v_top = t_bot + 40
    v_bot = bot_y - 22
    draw.rounded_rectangle([c3_l + 22, v_top, c3_r - 22, v_bot], radius=10, fill=(240, 253, 244), outline=(134, 239, 172), width=2)
    draw_badge(draw, c3_l + 36, v_top + 14, "工具增强裁判 · RDKit 实锤拦截", (220, 252, 231), GREEN, f_small_b, pad_x=10, pad_y=4)

    # 迷你代码块：确定性工具调用与返回
    draw.rounded_rectangle([c3_l + 34, v_top + 52, c3_r - 34, v_top + 132], radius=8, fill=(255, 255, 255), outline=(187, 247, 208), width=1)
    draw.text((c3_l + 44, v_top + 60), "verify_substructure_smarts:", fill=TEXT_SECONDARY, font=f_mono)
    draw.text((c3_l + 44, v_top + 82), "[c]-[O]-[c] (diaryl)  -> 0 matches", fill=RED, font=f_mono)
    draw.text((c3_l + 44, v_top + 104), "[c]-[O]-[C] (aryl-alk)-> 1 match", fill=GREEN, font=f_mono)

    p2_lines = wrap_text(
        draw,
        "裁判只读调用校验工具（独立通道隔离，不污染被测轨迹），实锤证据直接一票否决。\n\n效果：纯 Tier 2 κ 从 0.387 跃升至 0.705 / 0.698（新题集零调参）/ 0.786（4 新模型），并帮人工揪出首审漏检。",
        f_body,
        (c3_r - c3_l) - 72,
    )
    py = v_top + 144
    for ln in p2_lines:
        draw.text((c3_l + 36, py), ln, fill=TEXT_PRIMARY, font=f_body)
        py += 22

    # 页脚
    draw.text(
        (48, 778),
        "ChemAgent v1.1 · 所有分子结构、SMARTS 计数与模型原文摘录均可于开源仓库及在线 Badcase 实验室一键复算核验",
        fill=TEXT_MUTED,
        font=f_small,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG", optimize=True)


def wrap_text_smart(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    """中英混排智能折行：保持英文/数字/小数/百分比不断裂，且避开行首右标点与行尾孤立左括号。"""
    import re

    token_re = re.compile(r"[A-Za-z0-9_¥%+\-\.→/]+|\s+|.")
    no_line_start = set("，。、：；！？）》】”’%.,:;!?)]}")
    no_line_end = set("（(《【“‘")
    lines: list[str] = []

    for para in text.split("\n"):
        if not para:
            lines.append("")
            continue
        tokens = token_re.findall(para)
        cur = ""
        for tok in tokens:
            if not cur and tok.isspace():
                continue
            if tok in no_line_start and cur:
                cur += tok
                continue
            candidate = cur + tok
            w, _ = text_size(draw, candidate, font)
            if w > max_width and cur:
                if cur[-1] in no_line_end and len(cur) > 1:
                    carry = cur[-1]
                    lines.append(cur[:-1].rstrip())
                    cur = carry + tok.lstrip()
                else:
                    lines.append(cur.rstrip())
                    cur = tok.lstrip()
            else:
                cur = candidate
        if cur.strip():
            lines.append(cur.rstrip())
    return lines


def generate_ttv_pareto_shift_chart(output_path: Path) -> None:
    """生成 ChemAgent v1.2b Test-Time Verification 帕累托前沿推移图（高对比零重叠出版级布局）。"""
    W, H = 1600, 940
    img = Image.new("RGBA", (W, H), (*BG_LIGHT, 255))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(img)

    f_title = load_font(34, bold=True)
    f_sub = load_font(18)
    f_axis_title = load_font(19, bold=True)
    f_tick = load_font(16)
    f_legend = load_font(15, bold=True)
    f_star_t = load_font(16, bold=True)
    f_star_s = load_font(14)
    f_label = load_font(15, bold=True)
    f_label_sub = load_font(13)
    f_pill = load_font(14, bold=True)
    f_card_t = load_font(18, bold=True)
    f_card_b = load_font(15)
    f_foot = load_font(13)

    # 顶栏标题
    draw.text(
        (50, 30),
        "ChemAgent v1.2b · 推理期无答案自检（TTV）击穿帕累托前沿",
        fill=TEXT_PRIMARY,
        font=f_title,
    )
    draw.text(
        (50, 78),
        "Holdout-v2（N=30）同模型配对消融 · 含初稿+自检+重写全成本（All-In）· 180 题次全程 0 回退（Pass→Fail = 0）",
        fill=TEXT_SECONDARY,
        font=f_sub,
    )

    plot_l, plot_t, plot_r, plot_b = 104, 152, 1172, 768
    draw.rounded_rectangle(
        [plot_l - 14, plot_t - 14, plot_r + 18, plot_b + 16],
        radius=16,
        fill=CARD_BG,
        outline=BORDER_LIGHT,
        width=2,
    )

    x_min_val, x_max_val = 0.0040, 0.088
    y_min_val, y_max_val = 62.0, 100.0

    def map_x(cost: float) -> float:
        lo, hi = math.log10(x_min_val), math.log10(x_max_val)
        return plot_l + (math.log10(cost) - lo) / (hi - lo) * (plot_r - plot_l)

    def map_y(rate: float) -> float:
        return plot_b - (rate - y_min_val) / (y_max_val - y_min_val) * (plot_b - plot_t)

    # 网格与刻度
    for yv in [65, 70, 75, 80, 85, 90, 95, 100]:
        py = map_y(yv)
        draw.line([(plot_l, py), (plot_r, py)], fill=GRID_COLOR, width=1)
        lbl = f"{yv}%"
        tw, th = text_size(draw, lbl, f_tick)
        draw.text((plot_l - tw - 16, py - th // 2 - 1), lbl, fill=TEXT_SECONDARY, font=f_tick)

    for xv in [0.005, 0.010, 0.015, 0.02, 0.05, 0.08]:
        px = map_x(xv)
        draw.line([(px, plot_t), (px, plot_b)], fill=GRID_COLOR, width=1)
        lbl = f"¥{xv:.3f}" if xv < 0.02 else f"¥{xv:.2f}"
        tw, _ = text_size(draw, lbl, f_tick)
        draw.text((px - tw // 2, plot_b + 24), lbl, fill=TEXT_SECONDARY, font=f_tick)

    draw.line([(plot_l, plot_b), (plot_r, plot_b)], fill=TEXT_SECONDARY, width=2)
    draw.line([(plot_l, plot_t), (plot_l, plot_b)], fill=TEXT_SECONDARY, width=2)

    x_title = "每道严审通过题全成本（元 / 题，对数刻度 · 越靠左越省钱）"
    tw, _ = text_size(draw, x_title, f_axis_title)
    draw.text(((plot_l + plot_r - tw) // 2, plot_b + 58), x_title, fill=TEXT_PRIMARY, font=f_axis_title)
    draw.text((22, plot_t - 36), "严审通过率 (%)", fill=TEXT_PRIMARY, font=f_axis_title)

    # 半透明帕累托左移收益带（v1.2 新前沿 vs v1.1 旧前沿之间的收益区域）
    gain_poly = [
        (map_x(0.0095), map_y(86.7)),
        (map_x(0.0158), map_y(90.0)),
        (map_x(0.0682), map_y(96.7)),
        (map_x(0.0468), map_y(90.0)),
        (map_x(0.0100), map_y(86.7)),
    ]
    odraw.polygon(gain_poly, fill=(37, 99, 235, 24))
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)

    # v1.1 旧帕累托前沿（柔和浅灰虚线）
    old_frontier = [
        (0.0048, 66.7),
        (0.0064, 80.0),
        (0.0100, 86.7),
        (0.0468, 90.0),
        (0.0682, 96.7),
    ]
    old_mapped = [(map_x(c), map_y(r)) for c, r in old_frontier]
    for i in range(len(old_mapped) - 1):
        draw_dashed_line(draw, old_mapped[i], old_mapped[i + 1], fill=(176, 188, 204), width=2, dash_len=8, gap_len=6)

    # v1.2 新帕累托前沿（清透蓝实线）
    new_frontier = [
        (0.0048, 66.7),
        (0.0064, 80.0),
        (0.0095, 86.7),
        (0.0158, 90.0),
        (0.0682, 96.7),
    ]
    new_mapped = [(map_x(c), map_y(r)) for c, r in new_frontier]
    for i in range(len(new_mapped) - 1):
        draw.line([new_mapped[i], new_mapped[i + 1]], fill=(96, 165, 250), width=4)
    # 顶段新前沿强化深蓝
    draw.line([new_mapped[3], new_mapped[4]], fill=BLUE, width=4)

    # 左上角清爽图例栏（绝对空白区）
    leg_x, leg_y = plot_l + 18, plot_t + 14
    draw.rounded_rectangle([leg_x, leg_y, leg_x + 486, leg_y + 40], radius=10, fill=(248, 250, 252), outline=BORDER_LIGHT, width=1)
    # 图例 1: v1.2 新前沿
    draw.line([(leg_x + 16, leg_y + 20), (leg_x + 46, leg_y + 20)], fill=BLUE, width=4)
    draw.text((leg_x + 54, leg_y + 10), "v1.2 新前沿", fill=TEXT_PRIMARY, font=f_legend)
    # 图例 2: v1.1 旧前沿
    draw_dashed_line(draw, (leg_x + 162, leg_y + 20), (leg_x + 194, leg_y + 20), fill=(156, 168, 184), width=2, dash_len=6, gap_len=4)
    draw.text((leg_x + 202, leg_y + 10), "v1.1 旧前沿", fill=TEXT_SECONDARY, font=f_legend)
    # 图例 3: 突破旗舰双环
    draw.ellipse([leg_x + 314, leg_y + 11, leg_x + 332, leg_y + 29], outline=RED, width=2)
    draw.ellipse([leg_x + 318, leg_y + 15, leg_x + 328, leg_y + 25], fill=RED)
    draw.text((leg_x + 340, leg_y + 10), "v1.2 突破旗舰", fill=TEXT_PRIMARY, font=f_legend)

    def _draw_arrow(
        p1: tuple[float, float],
        p2: tuple[float, float],
        col: tuple[int, int, int],
        width: int = 4,
        start_pad: float = 13.0,
        end_pad: float = 18.0,
        dashed: bool = False,
    ) -> None:
        x1, y1 = p1
        x2, y2 = p2
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < start_pad + end_pad + 8:
            return
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        sx, sy = x1 + ux * start_pad, y1 + uy * start_pad
        ex, ey = x2 - ux * end_pad, y2 - uy * end_pad
        if dashed:
            draw_dashed_line(draw, (sx, sy), (ex, ey), fill=col, width=width, dash_len=7, gap_len=5)
        else:
            draw.line([(sx, sy), (ex, ey)], fill=col, width=width)
        px, py = -uy, ux
        tip = (ex + ux * 5, ey + uy * 5)
        head_l = 12 if width >= 4 else 9
        head_w = 7 if width >= 4 else 5
        left = (ex - ux * head_l + px * head_w, ey - uy * head_l + py * head_w)
        right = (ex - ux * head_l - px * head_w, ey - uy * head_l - py * head_w)
        draw.polygon([tip, left, right], fill=col)

    # 水平旗舰标尺虚线 + 醒目省钱胶囊
    draw_dashed_line(draw, (map_x(0.0158), map_y(90.0)), (map_x(0.0468), map_y(90.0)), fill=RED, width=2, dash_len=8, gap_len=6)
    draw_badge(
        draw,
        626,
        326,
        "同 90.0% 精度 · 成本仅 1/3（省 66%）",
        (254, 242, 242),
        RED,
        f_pill,
        pad_x=10,
        pad_y=4,
        outline=(252, 165, 165),
    )

    draw_dashed_line(draw, (map_x(0.0105), map_y(83.3)), (map_x(0.0660), map_y(83.3)), fill=TEAL, width=2, dash_len=8, gap_len=6)
    draw_badge(
        draw,
        742,
        388,
        "同 83.3% 精度 · 成本仅 1/6.3（省 84%）",
        (240, 253, 250),
        TEAL,
        f_pill,
        pad_x=10,
        pad_y=4,
        outline=(153, 246, 228),
    )

    # 模型推移箭头（主线粗实线，对照分支细虚线）
    _draw_arrow((map_x(0.0048), map_y(66.7)), (map_x(0.0105), map_y(83.3)), TEAL, width=4, end_pad=21)
    _draw_arrow((map_x(0.0048), map_y(66.7)), (map_x(0.0109), map_y(70.0)), (168, 180, 196), width=2, end_pad=14, dashed=True)
    _draw_arrow((map_x(0.0109), map_y(70.0)), (map_x(0.0139), map_y(80.0)), (45, 175, 162), width=2, end_pad=15, dashed=True)
    _draw_arrow((map_x(0.0064), map_y(80.0)), (map_x(0.0095), map_y(86.7)), ORANGE, width=4, end_pad=15)
    _draw_arrow((map_x(0.0095), map_y(86.7)), (map_x(0.0158), map_y(90.0)), RED, width=4, end_pad=22)

    # 先画背景参照点 deepseek-flash（空心灰圆，避免与 glm-5.3+Self-Reflect 视觉粘连）
    ds_x, ds_y = map_x(0.0100), map_y(86.7)
    draw.ellipse([ds_x - 7, ds_y - 7, ds_x + 7, ds_y + 7], fill=(255, 255, 255), outline=(120, 134, 152), width=2)

    # 点与零碰撞标签配置（基于数据点坐标自动留白）：
    # (title, sub, cost, pct, color, r, bx_offset_or_abs, by_offset_or_abs, is_abs, is_star, leader_mode)
    items = [
        # 旗舰参照
        ("qwen4-max (旗舰)", "96.7% · ¥0.0682", 0.0682, 96.7, PURPLE, 11, -214, -26, False, False, "none"),
        ("MiniMax-M4 (旗舰)", "90.0% · ¥0.0468", 0.0468, 90.0, SLATE, 10, 18, -22, False, False, "none"),
        ("glm-5.4 (旗舰)", "83.3% · ¥0.0660", 0.0660, 83.3, AMBER, 10, -102, 20, False, False, "none"),
        # 基线与对照分支
        ("qwen4-35b 基线", "66.7% · ¥0.0048", 0.0048, 66.7, SLATE, 10, 20, -10, False, False, "none"),
        ("glm-5.3 基线", "80.0% · ¥0.0064", 0.0064, 80.0, ORANGE, 10, -148, -26, False, False, "none"),
        ("qwen4 + Tool-v1", "70.0%（自动化偏见 ↓）", 0.0109, 70.0, (148, 163, 184), 8, 20, -24, False, False, "none"),
        ("qwen4 + Tool-v2", "80.0% · ¥0.0139（双轨修复）", 0.0139, 80.0, (45, 175, 162), 10, 22, -22, False, False, "none"),
        ("glm-5.3 + Self-Reflect", "86.7% · ¥0.0095（省过 deepseek）", 0.0095, 86.7, ORANGE, 9, 120, 286, True, False, "right_to_point"),
        # 两大明星突破点（高对比双环 + 粗框卡）
        ("glm-5.3 + Tool-v2 ★", "90.0% · ¥0.0158（+10.0 pp）", 0.0158, 90.0, RED, 14, -108, -102, False, True, "bottom_to_point"),
        ("qwen4 + Self-Reflect ★", "83.3% · ¥0.0105（+16.6 pp）", 0.0105, 83.3, TEAL, 14, 34, -64, False, True, "left_to_point"),
    ]

    for title, sub, cost, pct, col, r, ox, oy, is_abs, is_star, leader in items:
        cx, cy = map_x(cost), map_y(pct)
        bx = ox if is_abs else int(cx + ox)
        by = oy if is_abs else int(cy + oy)
        tf = f_star_t if is_star else f_label
        sf = f_star_s if is_star else f_label_sub
        w1, h1 = text_size(draw, title, tf)
        w2, h2 = text_size(draw, sub, sf)
        pad_x, pad_y = (12, 7) if is_star else (9, 5)
        bw = max(w1, w2) + pad_x * 2
        bh = h1 + h2 + pad_y * 2 + 3

        # 先画细引导线（置于点与卡片之下）
        if leader == "bottom_to_point":
            draw.line([(cx, by + bh), (cx, cy - r - 6)], fill=col, width=2)
        elif leader == "right_to_point":
            draw.line([(bx + bw, by + bh - 12), (cx - r - 2, cy - 3)], fill=col, width=2)
        elif leader == "left_to_point":
            draw.line([(bx, by + bh - 10), (cx + r + 5, cy - 4)], fill=col, width=2)

        # 画数据点
        if is_star:
            draw.ellipse([cx - r - 5, cy - r - 5, cx + r + 5, cy + r + 5], outline=col, width=3)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(255, 255, 255), width=2)

        # 画标签卡片
        card_fill = (255, 255, 255)
        draw.rounded_rectangle(
            [bx, by, bx + bw, by + bh],
            radius=9 if is_star else 7,
            fill=card_fill,
            outline=col if is_star else BORDER_LIGHT,
            width=2 if is_star else 1,
        )
        draw.text((bx + pad_x, by + pad_y - 1), title, fill=col if is_star else TEXT_PRIMARY, font=tf)
        draw.text((bx + pad_x, by + pad_y + h1 + 2), sub, fill=TEXT_SECONDARY, font=sf)

    # 右侧精简 3 张高可读性大字结论卡（智能折行，手机端清晰可读）
    side_x, side_w = 1210, 352
    cards = [
        (
            "1. 1/3～1/6 成本打平旗舰",
            RED,
            "glm-5.3 + 双轨 RDKit 自检达 27/30（90.0%），全成本 ¥0.0158/题，打平 MiniMax-M4 省 66%；\nqwen4-35b + 自反思达 83.3%（¥0.0105/题），打平 glm-5.4 省 84%。",
        ),
        (
            "2. 硬冲突门控 · 0/180 零回退",
            GREEN,
            "仅在给出硬矛盾证据时触发单轮改写，6 组 180 题次全部满足 Pass→Fail = 0；全部 24 条改写题经跨家族 judge_v2.1 盲审背书，人机一致率 95.8%（23/24）。",
        ),
        (
            "3. 破除“工具自动化偏见”",
            BLUE,
            "朴素挂工具（Tool-v1）让模型见数值绿灯就提前停机，qwen4 反跌至 70.0%。\n改为双轨强检（分槽填文本规则审计 + 结构工具审计）后，偏见消除，glm-5.3 合流达 90.0%。",
        ),
    ]
    cy_card = 152
    for title, accent, body in cards:
        wrapped = wrap_text_smart(draw, body, f_card_b, side_w - 50)
        line_h = 24
        ch = 58 + len(wrapped) * line_h
        draw.rounded_rectangle([side_x, cy_card, side_x + side_w, cy_card + ch], radius=14, fill=CARD_BG, outline=BORDER_LIGHT, width=2)
        draw.rounded_rectangle([side_x, cy_card, side_x + 8, cy_card + ch], radius=4, fill=accent)
        draw.text((side_x + 22, cy_card + 14), title, fill=accent, font=f_card_t)
        ty = cy_card + 46
        for ln in wrapped:
            draw.text((side_x + 22, ty), ln, fill=TEXT_SECONDARY, font=f_card_b)
            ty += line_h
        cy_card += ch + 20

    draw.text(
        (50, 886),
        "口径注：glm-5.3-flash 基线按去重唯一失败集 24/30（80.0%）计算净增益；qwen4+Tool-v2 裁判口径 24/30（80.0%）/ 最严人工 23/30（76.7%）；全实验 0 API 报错，实付总费 1.56 元。",
        fill=TEXT_MUTED,
        font=f_foot,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(output_path, format="PNG", optimize=True)


def main() -> None:
    pareto_path = ASSETS_DIR / "pareto_7model_v1.1.png"
    judge_path = ASSETS_DIR / "judge_evolution_v0.8_to_v1.1.png"
    anatomy_path = ASSETS_DIR / "fluoxetine_case_anatomy.png"
    ttv_pareto_path = ASSETS_DIR / "pareto_v1.2_ttv_shift.png"

    generate_pareto_chart(pareto_path)
    generate_judge_and_scissor_chart(judge_path)
    generate_fluoxetine_anatomy_chart(anatomy_path)
    generate_ttv_pareto_shift_chart(ttv_pareto_path)

    for p in (pareto_path, judge_path, anatomy_path, ttv_pareto_path):
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated {p.relative_to(ASSETS_DIR.parent.parent)} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
