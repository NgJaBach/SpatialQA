from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lexicon import COLORS, EDGES, HEAD_RE, HEADS, REL_OF, REL_RE, SIZES
from .scene import FR_INDEX, Obj, Scene, reverse


class ParseError(ValueError):
    pass


@dataclass
class Desc:
    quant: str = "def"
    head: str | None = None
    size: str | None = None
    color: str | None = None
    num: int | None = None
    block: str | None = None
    edge: str | None = None
    nested: list[tuple[str, "Desc"]] = field(default_factory=list)
    ordinal: int | None = None


_DESC_START = re.compile(
    rf"^(?:(?P<q>tất cả(?: các)?|mọi|bất kỳ|một|các|những) )?(?P<head>{HEAD_RE})(?: (?P<size>nhỏ|vừa|lớn))?"
    r"(?: màu (?P<color>vàng|đen|xanh))?(?: số (?P<num>\d+))?")
_QUANT = {"tất cả": "all", "tất cả các": "all", "mọi": "all", "bất kỳ": "any", "một": "any", "các": "all", "những": "all"}


def parse_desc(s: str) -> tuple[Desc, str]:
    s = s.strip()
    m = _DESC_START.match(s)
    if not m:
        raise ParseError(f"no description at {s[:40]!r}")
    d = Desc(quant=_QUANT.get(m.group("q") or "", "def"), head=HEADS[m.group("head")],
             size=SIZES.get(m.group("size") or ""), color=COLORS.get(m.group("color") or ""),
             num=int(m.group("num")) if m.group("num") else None)
    rest = s[m.end():]
    while rest.strip():
        r = rest.strip()
        m = re.match(r"^ở trong khối ([a-c])\b", r)
        if m:
            d.block, rest = m.group(1).upper(), r[m.end():]
            continue
        m = re.match(r"^chạm vào cạnh (dưới|trên|trái|phải) của (?:một khối|khối ([a-c])|khối này|nó)", r)
        if m:
            d.edge, rest = EDGES[m.group(1)], r[m.end():]
            if m.group(2):
                d.block = m.group(2).upper()
            continue
        m = re.match(r"^khác\b", r)
        if m:
            rest = r[m.end():]
            continue
        m = re.match(rf"^(?:và )?({REL_RE.pattern}) ", r)
        if m and _DESC_START.match(r[m.end():]):
            inner, rest = parse_desc(r[m.end():])
            d.nested.append((REL_OF[m.group(1)], inner))
            continue
        break
    return d, rest


def parse_full(s: str) -> Desc:
    d, rest = parse_desc(s)
    if rest.strip():
        raise ParseError(f"trailing text {rest.strip()[:40]!r}")
    return d


def _nested_rels(sc: Scene, a: Obj, b: Obj) -> list[str]:
    if a.block != b.block:
        return [r for r in sc.block_rel(a.block, b.block) if r != "DK"]
    return [r for r in sc.obj_rels_inferred(a.oid, b.oid) if r not in ("DK", "NaN")]


NUM_NEEDS_TWIN = True


def match(sc: Scene, d: Desc) -> list[Obj]:
    out = []
    for o in sc.objects:
        if d.head is not None and o.head != d.head:
            continue
        if d.size is not None and o.size != d.size:
            continue
        if d.color is not None and o.color != d.color:
            continue
        if d.block is not None and (d.block not in sc.blocks or o.block != sc.blocks.index(d.block)):
            continue
        if d.edge is not None and d.edge not in o.edges:
            continue
        if d.num is not None and (sc.number_of(o) != d.num or (NUM_NEEDS_TWIN and sc.twins(o) < 2)):
            continue
        out.append(o)
    if d.ordinal is not None:
        out = [out[d.ordinal - 1]] if 0 < d.ordinal <= len(out) else []
    for rel, inner in d.nested:
        targets = match(sc, inner)
        rv = reverse(rel)
        out = [o for o in out if any(t.oid != o.oid and rv in _nested_rels(sc, t, o) for t in targets)]
    return out


def _rel_and_rest(s: str) -> tuple[str, str]:
    m = re.match(rf"^({REL_RE.pattern}) (.+)$", s.strip())
    if not m:
        raise ParseError(f"no relation at {s[:40]!r}")
    return REL_OF[m.group(1)], m.group(2)


@dataclass
class Query:
    kind: str
    x: Desc | None = None
    y: Desc | None = None
    rels: list[str] = field(default_factory=list)
    negated: bool = False
    c0: Desc | None = None
    c1: Desc | None = None
    block: str | None = None


def eval_yn(sc: Scene, dx: Desc, rels: list[str], dy: Desc) -> list:
    t1, t2 = match(sc, dx), match(sc, dy)
    if not t1 or not t2:
        raise ParseError(f"empty match ({len(t1)}, {len(t2)})")
    F = sc.rels

    def has(x, y):
        f = F(x.oid, y.oid)
        return all(r in f for r in rels)

    def neg(x, y):
        f = F(x.oid, y.oid)
        return any(reverse(r) in f for r in rels) or "NaN" in f

    if len(t1) == 1 and len(t2) == 1:
        return ["Yes"] if has(t1[0], t2[0]) else ["No"] if any(reverse(r) in F(t1[0].oid, t2[0].oid) for r in rels) else ["DK"]
    a1, a2 = dx.quant == "all", dy.quant == "all"
    if a1 and a2:
        if all(has(x, y) for x in t1 for y in t2):
            return ["Yes"]
        return ["No"] if any(neg(x, y) for x in t1 for y in t2) else ["DK"]
    if a1:
        if any(all(has(x, y) for x in t1) for y in t2):
            return ["Yes"]
        return ["No"] if all(any(neg(x, y) for x in t1) for y in t2) else ["DK"]
    if a2:
        if any(all(has(x, y) for y in t2) for x in t1):
            return ["Yes"]
        return ["No"] if all(any(neg(x, y) for y in t2) for x in t1) else ["DK"]
    if any(has(x, y) for x in t1 for y in t2):
        return ["Yes"]
    return ["No"] if all(neg(x, y) for x in t1 for y in t2) else ["DK"]


def eval_fr(sc: Scene, dx: Desc, dy: Desc) -> list:
    t1, t2 = match(sc, dx), match(sc, dy)
    if not t1 or not t2:
        raise ParseError(f"empty match ({len(t1)}, {len(t2)})")
    rels: list[str] = []
    for x in t1:
        for y in t2:
            if x.oid == y.oid and len(t1) * len(t2) > 1:
                continue
            for r in sc.rels(x.oid, y.oid):
                if r not in rels:
                    rels.append(r)
    idx = sorted({FR_INDEX[r] for r in rels if r in FR_INDEX and r != "DK"})
    return idx or [7]


def eval_fb(sc: Scene, d: Desc, negated: bool, candidates: list[str]) -> list:
    hit = {sc.blocks[o.block] for o in match(sc, d) if o.block < len(sc.blocks)}
    if negated:
        return [c for c in candidates if c not in hit]
    return [c for c in candidates if c in hit]


def eval_co(sc: Scene, rels: list[str], dland: Desc, d0: Desc, d1: Desc) -> list:
    land = match(sc, dland)
    c0, c1 = match(sc, d0), match(sc, d1)
    if not land or not c0 or not c1:
        raise ParseError(f"empty match ({len(land)}, {len(c0)}, {len(c1)})")
    ok = [any(a.oid != l.oid and all(r in sc.rels(a.oid, l.oid) for r in rels) for a in c for l in land) for c in (c0, c1)]
    return [2] if all(ok) else [3] if not any(ok) else [0] if ok[0] else [1]


def eval_yn_in_block(sc: Scene, dx: Desc, block: str) -> list:
    t1 = match(sc, dx)
    if not t1:
        raise ParseError("empty match")
    inside = [sc.blocks[o.block] == block.upper() for o in t1 if o.block < len(sc.blocks)]
    ok = all(inside) if dx.quant == "all" else any(inside)
    return ["Yes"] if ok else ["No"]


def eval_fb_all(sc: Scene, d: Desc, negated: bool, candidates: list[str]) -> list:
    t = match(sc, d)
    homes = {sc.blocks[o.block] for o in t if o.block < len(sc.blocks)}
    hit = homes if len(homes) == 1 else set()
    return [c for c in candidates if (c not in hit) == negated]


def evaluate(sc: Scene, qy: Query, candidates: list[str] | None = None) -> list:
    if qy.kind == "yn_in_block":
        return eval_yn_in_block(sc, qy.x, qy.block or "")
    if qy.kind == "fb_all":
        return eval_fb_all(sc, qy.x, qy.negated, candidates or [])
    if qy.kind == "yn":
        return eval_yn(sc, qy.x, qy.rels, qy.y)
    if qy.kind == "fr":
        return eval_fr(sc, qy.x, qy.y)
    if qy.kind == "fb":
        return eval_fb(sc, qy.x, qy.negated, candidates or [])
    if qy.kind == "co":
        return eval_co(sc, qy.rels, qy.y, qy.c0, qy.c1)
    raise ParseError(f"query kind {qy.kind}")


def parse_yn(q: str) -> Query:
    s = q.lower().strip().rstrip("?").strip()
    if not s.endswith(" không"):
        raise ParseError("YN without 'không'")
    s = s[: -len(" không")]
    if s.startswith("có phải "):
        body = s[len("có phải "):]
        x_txt, _, rest = body.partition(" đều ")
        if not rest:
            raise ParseError("no 'đều'")
        dx = parse_full(x_txt)
        rel, y_txt = _rel_and_rest(rest)
    elif s.startswith("có ") and " nào " in s:
        x_txt, _, rest = s[3:].partition(" nào ")
        dx = parse_full(x_txt)
        dx.quant = "any" if dx.quant == "def" else dx.quant
        rel, y_txt = _rel_and_rest(rest)
    else:
        m = re.search(rf" có ({REL_RE.pattern}) ", s)
        if not m:
            raise ParseError("no ' có REL '")
        dx = parse_full(s[: m.start()])
        rel, y_txt = REL_OF[m.group(1)], s[m.end():]
    return Query("yn", x=dx, y=parse_full(y_txt), rels=[rel])


def parse_fr(q: str) -> Query:
    s = q.lower().strip().rstrip("?").strip()
    m = re.match(r"^mối quan hệ giữa (.+) là gì$", s)
    if not m:
        raise ParseError("FR frame")
    body = m.group(1)
    for k in [i.start() for i in re.finditer(r" và ", body)]:
        try:
            return Query("fr", x=parse_full(body[:k]), y=parse_full(body[k + 4:]))
        except ParseError:
            continue
    raise ParseError("FR split")


def parse_fb(q: str) -> Query:
    s = q.lower().strip().rstrip("?").strip()
    m = re.match(r"^khối nào (không )?chứa (?:bất kỳ )?(.+?)(?: nào)?$", s)
    if not m:
        raise ParseError("FB frame")
    return Query("fb", x=parse_full(m.group(2)), negated=bool(m.group(1)))


def parse_co(q: str, candidates: list[str]) -> Query:
    s = q.lower().strip().rstrip("?").strip()
    m = re.match(rf"^vật nào ({REL_RE.pattern}) (.+?): ", s)
    if not m:
        raise ParseError("CO frame")
    return Query("co", rels=[REL_OF[m.group(1)]], y=parse_full(m.group(2)),
                 c0=parse_full(candidates[0].lower()), c1=parse_full(candidates[1].lower()))


def parse_question(q: dict) -> Query:
    t = q["q_type"]
    if t == "YN":
        return parse_yn(q["question"])
    if t == "FR":
        return parse_fr(q["question"])
    if t == "FB":
        return parse_fb(q["question"])
    if t == "CO":
        return parse_co(q["question"], q["candidate_answers"])
    raise ParseError(f"q_type {t}")


def answer(sc: Scene, q: dict) -> list:
    return evaluate(sc, parse_question(q), q.get("candidate_answers"))
