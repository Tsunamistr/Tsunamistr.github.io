#!/usr/bin/env python3
"""Build the static notes site.

    python scripts/build.py

Reads   content/<section>/<group>/<slug>.md, content/sections.json
Writes  index.html, <section>/index.html, <section>/notes/<slug>.html
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
from pathlib import Path

import latex2mathml.converter as latex
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pypinyin import lazy_pinyin

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
TPL = ROOT / "templates"
SITE = "https://tsunamistr.github.io"

SECTION_META = {
    "cda": {
        "name": "商业数据分析",
        "groups": {
            "overview": "总览",
            "chapters": "章节笔记",
            "concepts": "概念卡片",
        },
    },
    "ai": {
        "name": "机器学习与大模型",
        "groups": {
            "weeks": "周笔记",
            "concepts": "知识点梳理",
            "extras": "面试速查",
        },
    },
    "huawei": {
        "name": "华为云大数据",
        "groups": {
            "chapters": "认证章节",
        },
    },
}

# ================================================================ helpers


def esc(t: str) -> str:
    return html.escape(t, quote=True)


def slugify(text: str, limit: int = 56) -> str:
    py = "".join(lazy_pinyin(text))
    s = re.sub(r"[^a-zA-Z0-9]+", "-", py).strip("-").lower()
    return s[:limit].strip("-") or "note"


TAG_RE = re.compile(r"<[^>]+>")


def plain(md: str) -> str:
    s = TAG_RE.sub("", md)
    s = re.sub(r"!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]|]+)(?:\|([^\]]*))?\]\]", lambda m: m.group(2) or m.group(1), s)
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[!([A-Za-z]+)\][+-]?", "", s)
    s = re.sub(r"==([^=\n]+)==", r"\1", s)
    s = re.sub(r"\$\$?", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"[*_`>#|]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def reading_minutes(text: str) -> int:
    cjk = sum(1 for c in text if is_cjk(c))
    latin = len(re.findall(r"[A-Za-z]+", text))
    return max(1, round((cjk + latin * 1.6) / 420))


CALLOUT_LABEL = {
    "NOTE": "注", "TIP": "提示", "WARNING": "注意", "IMPORTANT": "重要", "CAUTION": "当心",
    "ABSTRACT": "摘要", "SUMMARY": "摘要", "TLDR": "摘要", "INFO": "信息",
    "TODO": "待办", "QUESTION": "疑问", "FAQ": "常见问题", "SUCCESS": "完成",
    "DONE": "完成", "CHECK": "完成", "FAILURE": "失败", "FAIL": "失败",
    "DANGER": "危险", "ERROR": "错误", "BUG": "缺陷", "EXAMPLE": "示例",
    "QUOTE": "引用", "CITE": "引用", "HINT": "提示",
}


def fill(template: str, mapping: dict) -> str:
    out = template
    for k, v in mapping.items():
        out = out.replace("{{" + k + "}}", str(v))
    left = sorted(set(re.findall(r"\{\{([A-Z_]+)\}\}", out)))
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    return out


def tpl(name: str) -> str:
    return (TPL / name).read_text(encoding="utf-8")


# ================================================================ math

SUB_MAP = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6",
    "₇": "7", "₈": "8", "₉": "9", "₊": "+", "₋": "-", "₌": "=", "₍": "(",
    "₎": ")", "ₐ": "a", "ₑ": "e", "ₕ": "h", "ᵢ": "i", "ⱼ": "j", "ₖ": "k",
    "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₒ": "o", "ₚ": "p", "ᵣ": "r", "ₛ": "s",
    "ₜ": "t", "ᵤ": "u", "ᵥ": "v", "ₓ": "x",
})
SUP_MAP = str.maketrans({
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6",
    "⁷": "7", "⁸": "8", "⁹": "9", "⁺": "+", "⁻": "-", "⁼": "=", "⁽": "(",
    "⁾": ")", "ⁿ": "n", "ˣ": "x", "ʸ": "y", "ᵃ": "a", "ᵇ": "b", "ᶜ": "c",
})
SYMBOL_MAP = [
    ("×", r"\times "), ("·", r"\cdot "), ("・", r"\cdot "), ("⊙", r"\odot "),
    ("σ", r"\sigma "), ("α", r"\alpha "), ("μ", r"\mu "), ("θ", r"\theta "),
    ("Σ", r"\sum "), ("→", r"\to "), ("≈", r"\approx "), ("≤", r"\le "),
    ("≥", r"\ge "), ("≠", r"\ne "), ("∈", r"\in "), ("−", "-"),
    ("，", ","), ("。", "."),
]
FUNC_RE = re.compile(
    r"(?<![\\A-Za-z{])(tanh|softmax|sigmoid|relu|log|ln|exp|max|min|sign|argmax|argmin)"
    r"(?![A-Za-z}])")
SUB_RUN = re.compile(r"[₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ]+")
SUP_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿˣʸᵃᵇᶜ]+")


def normalize_math(src: str) -> str:
    s = src.replace("\\|", "|")
    s = re.sub(r"([A-Za-z])̃", r"\\tilde{\1}", s)
    s = SUB_RUN.sub(lambda m: "_{" + m.group().translate(SUB_MAP) + "}", s)
    s = SUP_RUN.sub(lambda m: "^{" + m.group().translate(SUP_MAP) + "}", s)
    for a, b in SYMBOL_MAP:
        s = s.replace(a, b)
    s = FUNC_RE.sub(lambda m: "\\operatorname{" + m.group(1) + "}", s)
    return s


def render_math(src: str, display: bool = False) -> str:
    try:
        node = latex.convert(normalize_math(src))
    except Exception:
        return f"<code>{esc(src)}</code>"
    if display:
        node = node.replace('display="inline"', 'display="block"')
    return node


def preprocess(text: str) -> str:
    out, in_fence = [], False
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "$$":
            j = i + 1
            while j < len(lines) and lines[j].strip() != "$$":
                j += 1
            if j < len(lines):
                body = " ".join(p.strip() for p in lines[i + 1:j]).strip()
                if body:
                    out.append("$$" + body + "$$")
                i = j + 1
                continue
            i += 1
            continue
        if line.strip().startswith("```"):
            lang = line.strip()[3:].strip().lower()
            if lang == "mathpad":
                j = i + 1
                while j < len(lines) and not lines[j].strip().startswith("```"):
                    j += 1
                expr = " ".join(x.strip() for x in lines[i + 1:j])
                out += ["", f"> Mathpad 绘图表达式（本站不执行）：`{expr}`", ""]
                i = j + 1
                continue
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if not in_fence:
            line = re.sub(r"^(#{1,6}\s+.*?)\s*\$\$+\s*$", r"\1", line)
            if line.lstrip().startswith("|"):
                parts = line.split("$")
                for k in range(1, len(parts), 2):
                    parts[k] = parts[k].replace("|", "\\|")
                line = "$".join(parts)
            line = re.sub(r"^\.\s+", "- ", line)
            line = re.sub(r"^(\s*)[-*]\s+\[ \]\s+", r"\1- ☐ ", line)
            line = re.sub(r"^(\s*)[-*]\s+\[[xX]\]\s+", r"\1- ☑ ", line)
            line = re.sub(r">\s*\[!([A-Za-z]+)\][+-]?\s*",
                          lambda m: "> **%s** " % CALLOUT_LABEL.get(m.group(1).upper(), m.group(1)),
                          line)
            line = re.sub(r"==([^=\n]+)==", r"<mark>\1</mark>", line)
        out.append(line)
        i += 1
    return "\n".join(out)


def clean_heading(t: str) -> str:
    t = re.sub(r"^[.\-·•\s]+", "", t).strip()
    return re.sub(r"\$+\s*$", "", t).strip()


# ================================================================ markdown

FORMATTER = HtmlFormatter(nowrap=True)
NOTE_LINKS: dict[str, str] = {}
NOTE_LINKS_LOWER: dict[str, str] = {}
CURRENT_SECTION = ""     # 当前正在渲染的 section id
CURRENT_HREF = ""        # 当前页面在 section 内的 href（notes/x.html）


def note_href(target: str) -> str:
    key = target.strip()
    anchor = ""
    if "#" in key:
        key, _, anchor = key.partition("#")
        key = key.strip()
        anchor = "#" + anchor.strip()

    href = NOTE_LINKS.get(key) or NOTE_LINKS_LOWER.get(key.lower()) or \
        NOTE_LINKS_LOWER.get(re.sub(r"\.md$", "", key).lower(), "")
    if not href:
        return ""
    # NOTE_LINKS 里存的是 `../<sec>/notes/x.html`，转成当前页面的相对地址
    m = re.match(r"^\.\./([^/]+)/(notes/[^/]+\.html)$", href)
    if m:
        sec, rel = m.group(1), m.group(2)
        if sec == CURRENT_SECTION:
            return rel.split("/", 1)[1] + anchor        # 同 section：x.html
        return f"../../{sec}/{rel}" + anchor            # 跨 section
    return href


def highlight_code(code: str, lang: str) -> str:
    try:
        lexer = get_lexer_by_name(lang) if lang else TextLexer()
    except Exception:
        lexer = TextLexer()
    body = highlight(code, lexer, FORMATTER)
    cls = f' class="language-{esc(lang)}"' if lang else ""
    return f'<pre class="code"><code{cls}>{body}</code></pre>'


def build_md() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": True, "linkify": True, "typographer": False})
    md.enable(["table", "strikethrough"])

    def math_inline(state, silent):
        src, pos = state.src, state.pos
        if src[pos] != "$" or src.startswith("$$", pos):
            return False
        end = pos + 1
        while True:
            end = src.find("$", end)
            if end < 0:
                return False
            if src[end - 1] != "\\":
                break
            end += 1
        content = src[pos + 1:end]
        if (not content.strip() or content.startswith(" ") or content.endswith(" ")
                or "\n" in content or len(content) > 200):
            return False
        if not silent:
            tok = state.push("html_inline", "", 0)
            tok.content = f'<span class="math">{render_math(content)}</span>'
        state.pos = end + 1
        return True

    def wikilink(state, silent):
        src, pos = state.src, state.pos
        if not src.startswith("[[", pos):
            return False
        end = src.find("]]", pos + 2)
        if end < 0 or end - pos > 160:
            return False
        inner = src[pos + 2:end]
        target, _, alias = inner.partition("|")
        label = (alias or target).strip()
        href = note_href(target)
        if not silent:
            tok = state.push("html_inline", "", 0)
            tok.content = (f'<a class="wikilink" href="{href}">{esc(label)}</a>' if href
                           else f'<span class="wikilink is-missing">{esc(label)}</span>')
        state.pos = end + 2
        return True

    def table_open(self, tokens, idx, options, env):
        return '<div class="table-wrap"><table>'

    def table_close(self, tokens, idx, options, env):
        return "</table></div>"

    def math_block(state, start_line, end_line, silent):
        pos = state.bMarks[start_line] + state.tShift[start_line]
        line = state.src[pos:state.eMarks[start_line]].strip()
        if not (line.startswith("$$") and line.endswith("$$") and len(line) > 5):
            return False
        if not silent:
            tok = state.push("html_block", "", 0)
            tok.content = (f'<div class="math-block">'
                           f'{render_math(line[2:-2].strip(), display=True)}</div>\n')
            state.line = start_line + 1
        return True

    def link_open(self, tokens, idx, options, env):
        href = tokens[idx].attrGet("href") or ""
        if href.startswith("http"):
            tokens[idx].attrSet("target", "_blank")
            tokens[idx].attrSet("rel", "noopener")
        return ""

    def fence(self, tokens, idx, options, env):
        info = tokens[idx].info.strip().split()[0] if tokens[idx].info else ""
        return highlight_code(tokens[idx].content, info)

    md.inline.ruler.before("escape", "math_inline", math_inline)
    md.inline.ruler.before("escape", "wikilink", wikilink)
    md.block.ruler.before("paragraph", "math_block", math_block, {"alt": ["paragraph"]})
    md.add_render_rule("fence", fence)
    md.add_render_rule("table_open", table_open)
    md.add_render_rule("table_close", table_close)
    md.add_render_rule("link_open", link_open)
    return md


def render_note(md: MarkdownIt, text: str):
    tokens = md.parse(text)
    if tokens and tokens[0].type == "heading_open" and tokens[0].tag == "h1":
        del tokens[0:3]
    toc = []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag in ("h2", "h3"):
            inline = tokens[i + 1]
            inline.content = clean_heading(inline.content)
            title = clean_heading(plain(inline.content))
            hid = slugify(title, 48) or f"sec-{i}"
            tok.attrSet("id", hid)
            toc.append({"level": int(tok.tag[1]), "text": title, "id": hid})
    if any(t["level"] == 2 for t in toc):
        toc = [t for t in toc if t["level"] == 2]
    else:
        toc = [t for t in toc if t["level"] == 3]
    return md.renderer.render(tokens, md.options, {}), toc[:16]


# ================================================================ collect

sections_json = json.loads((CONTENT / "sections.json").read_text(encoding="utf-8"))

site = []
for sec in sections_json:
    sid = sec["id"]
    meta = SECTION_META[sid]
    groups = []
    for gid in meta["groups"]:
        folder = CONTENT / sid / gid
        if not folder.exists():
            continue
        files = sorted(folder.glob("*.md"))
        if not files:
            continue
        items = []
        for f in files:
            # 同步时文件名是 rel 里的 "/" 换成 "__"
            stem = f.stem
            parts = stem.split("__")
            name = parts[-1]
            # 去掉冗余的「 - 笔记」后缀
            name = re.sub(r"\s*-\s*(笔记|复习笔记)$", "", name).strip()
            # 第10章 xxx -> 第 10 章 · xxx（统一数字两侧空格）
            name = re.sub(r"^第(\d+)章\s*", lambda m: f"第 {m.group(1)} 章 · ", name)

            # 排序键：weekN / 第N章 / 数字前缀 优先，其次原文件名
            # 注意：name 此时可能已被改写成「第 10 章 · xxx」，正则要容忍空格
            order = 9999
            m_week = re.match(r"[Ww]eek(\d+)", parts[0])
            m_ch = re.match(r"^第\s*(\d+)\s*章", name)
            m_num = re.match(r"^(\d+(?:\.\d+)?)\s", name)
            if m_week:
                order = int(m_week.group(1)) * 10
            elif m_ch:
                order = int(m_ch.group(1)) * 10
            elif m_num:
                p = m_num.group(1).split(".")
                order = (int(p[0]) * 100 + (int(p[1]) if len(p) > 1 else 0)) * 10

            # 周笔记显示周次，方便导航
            if m_week and len(parts) > 1:
                name = f'Week {m_week.group(1)} · {name}'

            title = name or stem
            items.append({"file": f, "stem": stem, "title": title,
                          "group": gid, "order": order})
        items.sort(key=lambda it: (it["order"], it["stem"]))
        groups.append({"id": gid, "name": meta["groups"][gid], "items": items})
    site.append({"id": sid, "name": meta["name"], "desc": sec["desc"],
                 "count": sum(len(g["items"]) for g in groups), "groups": groups})

# 全局 slug 表（用于双链）
for sec in site:
    for g in sec["groups"]:
        for it in g["items"]:
            slug = slugify(it["title"])
            it["slug"] = slug
            it["href"] = f'notes/{slug}.html'
            it["section"] = sec
            for key in (it["title"], it["stem"], it["stem"].replace("__", "/")):
                NOTE_LINKS.setdefault(key, f"../{sec['id']}/{it['href']}")
            # 别名：Obsidian 里常用「xxx - 笔记」「xxx - 复习笔记」的双链写法
            base = it["stem"].split("__")[-1]
            for alias in (base, base + " - 笔记", base + " - 复习笔记",
                          base.replace(" - 笔记", "").replace(" - 复习笔记", "")):
                NOTE_LINKS.setdefault(alias, f"../{sec['id']}/{it['href']}")
            # 华为云只有「- 复习笔记」入库，指向「- 笔记」的双链重定向到它
            if base.endswith(" - 复习笔记"):
                NOTE_LINKS.setdefault(base[:-len(" - 复习笔记")] + " - 笔记",
                                      f"../{sec['id']}/{it['href']}")
for k, v in NOTE_LINKS.items():
    NOTE_LINKS_LOWER.setdefault(k.lower(), v)
    NOTE_LINKS_LOWER.setdefault(re.sub(r"\.md$", "", k).lower(), v)

TOTAL = sum(s["count"] for s in site)

# ================================================================ build

base_tpl = tpl("base.html")
note_tpl = tpl("note.html")
md = build_md()


def section_label(section) -> str:
    """右上角显示当前所在部分；不再放三个跳转按钮。"""
    if section is None:
        return f"共 {TOTAL} 篇"
    return f'{esc(section["name"])} · {section["count"]} 篇'


def sidebar(section, current_href: str) -> str:
    """侧边栏在 notes/ 目录内，链接指向同级 html 文件。"""
    parts = ['<nav class="side-nav" aria-label="目录">']
    parts.append(f'<p class="side-section"><a href="../index.html">{esc(section["name"])}</a></p>')
    for g in section["groups"]:
        parts.append(f'<p class="side-group">{esc(g["name"])}</p><ul>')
        for it in g["items"]:
            name = it["href"].split("/", 1)[1]      # notes/xxx.html -> xxx.html
            cls = "side-link is-current" if it["href"] == current_href else "side-link"
            parts.append(f'<li><a class="{cls}" href="{name}">{esc(it["title"])}</a></li>')
        parts.append("</ul>")
    parts.append("</nav>")
    return "".join(parts)


def page_nav(prev, nxt) -> tuple[str, str]:
    def link(it, label, side):
        if not it:
            return ""
        name = it["href"].split("/", 1)[1]          # notes/xxx.html -> xxx.html
        return (f'<a class="page-nav-link page-nav-{side}" href="{name}">'
                f'<span>{label}</span><strong>{esc(it["title"])}</strong></a>')
    return link(prev, "上一篇", "prev"), link(nxt, "下一篇", "next")


# ---- 首页
cards = []
for s in site:
    groups_desc = " · ".join(f'{g["name"]} {len(g["items"])}' for g in s["groups"])
    cards.append(
        f'<a class="sec-card" href="{s["id"]}/index.html">'
        f'<h2>{esc(s["name"])}<span>{s["count"]} 篇</span></h2>'
        f'<p>{esc(s["desc"])}</p>'
        f'<p class="sec-meta">{esc(groups_desc)}</p>'
        f'</a>'
    )
home_body = fill(tpl("home.html"), {"TOTAL": TOTAL, "SECTIONS": "".join(cards)})
(ROOT / "index.html").write_text(fill(base_tpl, {
    "TITLE": "学习笔记 · Yang Zuheng",
    "DESC": f"Yang Zuheng 的学习笔记：商业数据分析、机器学习与大模型、华为云大数据三部分共 {TOTAL} 篇。",
    "CANONICAL": f"{SITE}/",
    "ROOT": "",
    "BODY": home_body,
    "OG_TYPE": "website",
    "YEAR": "2026",
    "SECTION_LABEL": section_label(None),
}), encoding="utf-8")

print(f"home: {TOTAL} notes in {len(site)} sections")

# ---- 各 section
for s in site:
    out_dir = ROOT / s["id"]
    notes_dir = out_dir / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)

    blocks = []
    for g in s["groups"]:
        rows = "".join(
            f'<li class="idx-item" data-title="{esc(it["title"])}">'
            f'<a href="notes/{it["slug"]}.html">{esc(it["title"])}</a></li>'
            for it in g["items"]
        )
        blocks.append(f'<section class="idx-group"><h2>{esc(g["name"])}'
                      f'<span>{len(g["items"])}</span></h2><ul>{rows}</ul></section>')

    body = fill(tpl("section.html"), {
        "SECTION_NAME": esc(s["name"]),
        "SECTION_DESC": esc(s["desc"]),
        "GROUPS": "".join(blocks),
    })
    (out_dir / "index.html").write_text(fill(base_tpl, {
        "TITLE": f'{s["name"]} · 学习笔记 · Yang Zuheng',
        "DESC": esc(s["desc"]),
        "CANONICAL": f'{SITE}/{s["id"]}/index.html',
        "ROOT": "../",
        "BODY": body,
        "OG_TYPE": "website",
    "YEAR": "2026",
        "SECTION_LABEL": section_label(s),
    }), encoding="utf-8")

    # ---- 每篇笔记
    CURRENT_SECTION = s["id"]
    flat = [it for g in s["groups"] for it in g["items"]]
    expected = set()
    for idx, it in enumerate(flat):
        expected.add(f'{it["slug"]}.html')
        raw = it["file"].read_text(encoding="utf-8")
        body_html, toc = render_note(md, preprocess(raw))

        excerpt = ""
        for blk in re.split(r"\n\s*\n", raw):
            b = blk.strip()
            if not b or b.startswith(("#", "|", "```", "<", "---", "!", "[", ">")):
                continue
            first = re.sub(r"^([-*+]\s+|\d+\.\s+)", "", b.splitlines()[0])
            cand = plain(first)[:88]
            if len(cand) >= 12 and not re.match(r"^[（(\[【].*[）)\]】]$", cand):
                excerpt = cand
                break
        if not excerpt:
            excerpt = f'{s["name"]} · {reading_minutes(plain(raw))} 分钟'

        toc_html = "".join(
            f'<li class="toc-l{t["level"]}"><a href="#{t["id"]}">{esc(t["text"])}</a></li>'
            for t in toc)
        toc_html = f'<ol class="toc">{toc_html}</ol>' if toc_html else ""

        prev_it = flat[idx - 1] if idx > 0 else None
        next_it = flat[idx + 1] if idx + 1 < len(flat) else None
        prev_html, next_html = page_nav(prev_it, next_it)

        body = fill(note_tpl, {
            "SECTION_NAME": esc(s["name"]),
            "COUNT": len(flat),
            "GROUP_NAME": esc(next(g["name"] for g in s["groups"] if g["id"] == it["group"])),
            "TITLE": esc(it["title"]),
            "MINUTES": reading_minutes(plain(raw)),
            "SIDEBAR": sidebar(s, it["href"]),
            "TOC": toc_html,
            "CONTENT": body_html,
            "PREV": prev_html,
            "NEXT": next_html,
        })
        (notes_dir / f'{it["slug"]}.html').write_text(fill(base_tpl, {
            "TITLE": f'{it["title"]} · {s["name"]}',
            "DESC": esc(excerpt),
            "CANONICAL": f'{SITE}/{s["id"]}/{it["href"]}',
            "ROOT": "../../",
            "BODY": body,
            "OG_TYPE": "article",
            "YEAR": "2026",
            "SECTION_LABEL": section_label(s),
        }), encoding="utf-8")

    for stale in notes_dir.glob("*.html"):
        if stale.name not in expected:
            stale.unlink()
            print(f"  removed stale {s['id']}/notes/{stale.name}")

    print(f"{s['id']:8} {len(flat):3} notes")

print(f"\nbuilt {TOTAL} notes across {len(site)} sections")
