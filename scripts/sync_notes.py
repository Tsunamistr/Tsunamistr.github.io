#!/usr/bin/env python3
"""Sync markdown notes from the private Obsidian vault into content/.

    python scripts/sync_notes.py [--vault PATH] [--dry-run] [--no-images]

Structures the site by vault folder. Three sections are published:

    cda      <- <vault>/CDA II
    ai       <- <vault>/人工智能算法
    huawei   <- <vault>/华为云大数据工作级认证

Excluded on purpose (per project decision):
  * 题库 / 习题(CQuiz) / 问卷调查      测试题，不属于笔记正文
  * 100% 纯代码文件（SFT/DPO/RLHF PY） 只有代码没有讲解
  * 作业 / 课程作业 / 作业复盘        作业题与答案，不是知识笔记
  * 华为云 " - 笔记" 原文逐页转录     与 " - 复习笔记" 重复，只留归纳版

Embedded images (![[附件/第10章/x.jpeg]]) are converted to WebP and copied
under assets/img/<section>/<group>/.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
IMGROOT = ROOT / "assets" / "img"
DEFAULT_VAULT = Path(r"B:\学习库\学习库")

# ---------------------------------------------------------------- 章节定义

SECTIONS = [
    {
        "id": "cda",
        "name": "商业数据分析",
        "desc": "描述统计、推断检验、用户画像、指标体系与数据治理。CDA Level II 的 14 章系统笔记，另附 30 张概念卡片。",
        "src": "CDA II",
    },
    {
        "id": "ai",
        "name": "机器学习与大模型",
        "desc": "从机器学习基础到 NLP、Transformer，再到大模型微调对齐、RAG 与部署落地，20 周课程笔记。",
        "src": "人工智能算法",
    },
    {
        "id": "huawei",
        "name": "华为云大数据",
        "desc": "华为云大数据工作级认证：MRS、DGC、DLI 等组件部署与实操的复习笔记。",
        "src": "华为云大数据工作级认证",
    },
]

# ---------------------------------------------------------------- 排除规则

EXCLUDE_NAME = re.compile(r"CQuiz|习题\(CQuiz\)|复习题库|问卷调查|Easy TikZ 3D 测试")
# 拓展链接 = 当周附带的小材料（模板片段、补充链接），不属于笔记正文
EXCLUDE_DIR = {"附件/对话", "拓展链接"}
EXCLUDE_HUAWEI_NOTE = re.compile(r"\s-\s笔记$")    # 只留「- 复习笔记」
PURE_CODE_RATIO = 0.92                            # 代码占比超过即视为代码文件

FENCE = re.compile(r"^```.*?^```", re.S | re.M)
EMBED = re.compile(r"!\[\[([^\]|]+?)(?:\|[^\]]*)?\]\]")


def code_ratio(text: str) -> float:
    if not text:
        return 0.0
    code = sum(len(m.group(0)) for m in FENCE.finditer(text))
    return code / len(text)


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return text
    parts = text.split("---", 2)
    return parts[2].lstrip("\n") if len(parts) >= 3 else text


WIN_PATH = re.compile(r"[A-Za-z]:\\[^\s`）)\"'<>|]*[\\/]?")


def scrub_paths(text: str) -> str:
    def repl(m: re.Match) -> str:
        raw = m.group(0).rstrip("\\/")
        name = raw.replace("\\", "/").rstrip("/").split("/")[-1]
        return name or "本地文件"
    return WIN_PATH.sub(repl, text)


# ---------------------------------------------------------------- 图片处理

def _webp_cache() -> dict[str, str]:
    p = IMGROOT / ".cache.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def safe_name(stem: str) -> str:
    """保留中文与常规字符，只替换文件系统/URL 里的危险字符。

    之前用 [^A-Za-z0-9._-] 会把中文全部替换成下划线，
    导致「图3-1 股价走势线图」和「表3-1 名义变量的统计量」
    都变成 _3-1_.webp 而互相覆盖。这里保留中文，只清理危险字符。
    """
    s = stem.replace("/", "-").replace("\\", "-")
    s = re.sub(r'[<>:"|?*\x00-\x1f]+', "-", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:80] or "img"


def url_quote_path(p: str) -> str:
    """把路径里的每个片段做 URL 编码，只保留常规字符。

    markdown 的 ![](url) 遇到未编码的括号会被提前截断，
    空格在部分渲染器里也会出问题，这里统一编码。
    """
    from urllib.parse import quote
    return "/".join(quote(seg, safe="") for seg in p.split("/") if seg)


def convert_image(src: Path, dest_dir: Path, cache: dict, no_images: bool) -> str | None:
    """Copy src as WebP under dest_dir, return the filename."""
    key = str(src)
    if key in cache:
        hit = dest_dir / cache[key]
        if hit.exists():
            return cache[key]

    dest = dest_dir / (safe_name(src.stem) + ".webp")
    # 仍可能撞名（同名不同扩展），加序号兜底
    n = 2
    while dest.exists() and cache.get(key) != dest.name and dest.name not in cache.values():
        if str(src) in cache:
            break
        dest = dest_dir / f"{safe_name(src.stem)}-{n}.webp"
        n += 1

    if no_images:
        return None

    try:
        from PIL import Image
        dest_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGB")
            w, h = im.size
            if w > 1600:
                im = im.resize((1600, round(h * 1600 / w)), Image.LANCZOS)
            im.save(dest, "WEBP", quality=82, method=4)
    except Exception as e:
        print(f"    ! image failed {src.name}: {e}")
        return None

    cache[key] = dest.name
    return dest.name


def process_embeds(text: str, src_root: Path, section_id: str, group: str,
                   cache: dict, no_images: bool) -> str:
    def repl(m: re.Match) -> str:
        rel = m.group(1).strip()
        src = src_root / rel
        if not src.exists():
            # 附件可能位于笔记同级目录，做一次兜底查找
            cand = list(src_root.rglob(Path(rel).name))
            if not cand:
                return f"*（图片 {Path(rel).name} 未找到）*"
            src = cand[0]
        # 按原目录结构分桶：附件/第3章/x.jpeg -> cda/chapters/第3章/x.webp
        sub = Path(rel).parent
        dest_dir = IMGROOT / section_id / group / sub
        name = convert_image(src, dest_dir, cache, no_images)
        if not name:
            return f"*（图片 {Path(rel).name}）*"
        # 文件名里的括号、空格会截断 markdown 链接，统一做 URL 编码
        safe = url_quote_path((sub.as_posix() + "/" + name))
        url = f"../../assets/img/{section_id}/{group}/{safe}"
        return f"![{Path(rel).stem}]({url})"

    return EMBED.sub(repl, text)


# ---------------------------------------------------------------- 分组

def cda_group(rel: str) -> tuple[str, int | None]:
    """CDA II: 第X章 -> chapters, 附件/概念解释 -> concepts, 根目录 -> overview."""
    m = re.match(r"第(\d+)章", rel)
    if m:
        return "chapters", int(m.group(1))
    if "概念解释" in rel:
        return "concepts", None
    return "overview", None


def ai_group(rel: str) -> tuple[str, int | None]:
    """人工智能算法: week -> weeks, 知识点梳理 -> concepts, 面试速查 -> extras."""
    m = re.search(r"[Ww]eek(\d+)", rel)
    if m:
        return "weeks", int(m.group(1))
    if "知识点梳理" in rel:
        return "concepts", None
    if "面试速查" in rel:
        return "extras", None
    return "extras", None


def huawei_group(rel: str) -> tuple[str, int | None]:
    """华为云: 按章节号 1 / 2 / 3.1 / 3.2 … 排序。"""
    m = re.match(r"(\d+(?:\.\d+)?)\s", rel)
    if m:
        parts = m.group(1).split(".")
        num = int(parts[0]) * 100 + (int(parts[1]) if len(parts) > 1 else 0)
        return "chapters", num
    return "chapters", 9999


GROUP_OF = {"cda": cda_group, "ai": ai_group, "huawei": huawei_group}

GROUP_META = {
    ("cda", "overview"): ("总览", "考试大纲、复习规划与考点详解"),
    ("cda", "chapters"): ("章节笔记", "第 1-14 章系统笔记"),
    ("cda", "concepts"): ("概念卡片", "单个统计与建模概念的精讲"),
    ("ai", "weeks"): ("周笔记", "Week 1-20 课程笔记"),
    ("ai", "concepts"): ("知识点梳理", "分周汇总与单点知识卡片"),
    ("ai", "extras"): ("面试速查", "面试高频问题速查表"),
    ("huawei", "chapters"): ("认证章节", "1 - 6 章复习笔记"),
}


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vault", default=str(DEFAULT_VAULT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    vault = Path(args.vault)
    cache = _webp_cache()
    site_index = []
    total = 0
    skipped = []

    for sec in SECTIONS:
        src_root = vault / sec["src"]
        if not src_root.exists():
            print(f"!! missing section: {src_root}")
            continue

        notes = []
        for path in sorted(src_root.rglob("*.md")):
            rel = path.relative_to(src_root).as_posix()

            if any(d in rel for d in EXCLUDE_DIR):
                skipped.append((sec["id"], rel, "聊天记录"))
                continue
            if EXCLUDE_NAME.search(path.stem):
                skipped.append((sec["id"], rel, "题库/习题"))
                continue
            if sec["id"] == "huawei" and EXCLUDE_HUAWEI_NOTE.search(path.stem):
                skipped.append((sec["id"], rel, "与复习笔记重复"))
                continue
            if re.search(r"作业|复盘", path.stem) or "作业复盘" in rel:
                skipped.append((sec["id"], rel, "作业"))
                continue

            raw = path.read_text(encoding="utf-8", errors="replace")
            if code_ratio(raw) >= PURE_CODE_RATIO:
                skipped.append((sec["id"], rel, "纯代码文件"))
                continue

            group, order = GROUP_OF[sec["id"]](rel)
            notes.append({
                "rel": rel, "path": path, "group": group, "order": order,
                "title": re.sub(r"\s*-\s*(笔记|复习笔记)$", "", path.stem).strip(),
            })

        sec_notes = 0
        # 组内排序：有章节号按号排，否则按标题
        notes.sort(key=lambda n: (
            n["group"],
            n["order"] if n["order"] is not None else 99999,
            n["title"],
        ))
        for n in notes:
            raw = n["path"].read_text(encoding="utf-8", errors="replace")
            text = strip_frontmatter(raw)
            text = scrub_paths(text)
            if not args.no_images:
                text = process_embeds(text, src_root, sec["id"], n["group"], cache, False)
            else:
                text = process_embeds(text, src_root, sec["id"], n["group"], cache, True)

            out = CONTENT / sec["id"] / n["group"] / (n["rel"].replace("/", "__"))
            out = out.with_suffix(".md")
            if args.dry_run:
                print(f"  [{sec['id']}] {n['group']:10} {n['title'][:44]}")
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8", newline="\n")
            n["out"] = out
            sec_notes += 1

        site_index.append({
            "id": sec["id"],
            "name": sec["name"],
            "desc": sec["desc"],
            "count": sec_notes,
            "groups": sorted({n["group"] for n in notes}),
        })
        total += sec_notes
        print(f"{sec['id']:8} {sec_notes:3} notes")

    if not args.dry_run:
        (IMGROOT).mkdir(parents=True, exist_ok=True)
        (IMGROOT / ".cache.json").write_text(
            json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        (CONTENT / "sections.json").write_text(
            json.dumps(site_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\ntotal {total} notes")
    kinds: dict[str, int] = {}
    for _, _, why in skipped:
        kinds[why] = kinds.get(why, 0) + 1
    print("skipped:", kinds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
