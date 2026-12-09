from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .lexicon import COLORS, DISCOURSE, EDGE_RE, EDGES, HEADS, OBJ_RE, QUANTITIES, REL_OF, REL_RE, SIZES
from .scene import Obj, Scene

TOKEN_RE = re.compile(
    r"(?P<edge>" + EDGE_RE.pattern.replace("(?P<", "(?P<e_") + r")"
    r"|(?P<rel>" + REL_RE.pattern + r")"
    r"|(?P<block>\bkhối (?:[a-c]\b|này\b))"
    r"|(?P<pron>\bnó\b|\bcái này\b)"
    r"|(?P<obj>\b" + OBJ_RE.pattern.replace("(?P<", "(?P<o_") + r")"
    r"|(?P<bare>\b[a-c]\b)"
    r"|(?P<co>\bcó\b)"
    r"|(?P<conj>\bvà\b|,)"
)


@dataclass
class Mention:
    kind: str
    text: str
    head: str | None = None
    size: str | None = None
    color: str | None = None
    num: int | None = None
    qty: int = 0
    block: str | None = None
    edge: str | None = None


@dataclass
class ParseStats:
    sentences: int = 0
    unparsed: list[str] = field(default_factory=list)
    implicit_objects: int = 0


def _mention_from(m: re.Match) -> Mention:
    g = m.groupdict()
    if g.get("edge"):
        return Mention("edge", g["edge"], edge=EDGES[g["e_edge"]], block=g.get("e_block"))
    if g.get("rel"):
        return Mention("rel", g["rel"])
    if g.get("block"):
        return Mention("block", g["block"], block=g["block"].split()[1])
    if g.get("pron"):
        return Mention("pron", g["pron"])
    if g.get("obj"):
        head = HEADS[g["o_head"]]
        qty = QUANTITIES.get(g.get("o_qty") or "", 0)
        return Mention("newobj" if qty else "obj", g["obj"], head=head, size=SIZES.get(g.get("o_size") or ""),
                       color=COLORS.get(g.get("o_color") or ""), num=int(g["o_num"]) if g.get("o_num") else None, qty=qty)
    if g.get("bare"):
        return Mention("block", g["bare"], block=g["bare"])
    if g.get("conj"):
        return Mention("conj", g["conj"])
    return Mention("co", g.get("co") or "")


def tokenize(s: str) -> list[Mention]:
    return [_mention_from(m) for m in TOKEN_RE.finditer(s)]


class StoryParser:
    def __init__(self, pronoun: str = "last_subject", relclause: str = "nosep", block_clauses: bool = True,
                 block_pron_land: str = "prev_subject", contain_subject: str = "all", inverted_relclause: bool = True,
                 pron_land_keeps_focus: bool = True) -> None:
        self.pronoun = pronoun
        self.relclause = relclause
        self.block_clauses, self.block_pron_land = block_clauses, block_pron_land
        self.contain_subject = contain_subject
        self.inverted_relclause = inverted_relclause
        self.pron_land_keeps_focus = pron_land_keeps_focus
        self._focus: int | None = None
        self.this_policy: str | None = None

    def _new(self, sc: Scene, m: Mention, n: int | None = None) -> list[Obj]:
        if self.cur is None:
            if not sc.blocks:
                sc.block_index("A")
            self.cur = 0
        b = self.cur
        out = [sc.add_object(b, m.head or "unknown", m.size, m.color) for _ in range(n or max(m.qty, 1))]
        self.last_new = out[-1]
        return out

    def _resolve(self, sc: Scene, m: Mention) -> Obj:
        def ok(o: Obj) -> bool:
            return ((m.head is None or o.head == m.head) and (m.size is None or o.size == m.size)
                    and (m.color is None or o.color == m.color))
        blocks = [self.cur] if self.cur is not None else []
        blocks += [b for b in reversed(sorted({o.block for o in sc.objects} | set(range(len(sc.blocks))))) if b not in blocks]
        for b in blocks:
            cands = [o for o in sc.in_block(b) if ok(o)]
            if m.num is not None:
                exact = [o for o in cands if o.attrs() == (m.head, m.size, m.color)] or cands
                if len(exact) >= m.num:
                    return exact[m.num - 1]
            elif cands:
                return cands[0]
        self.stats.implicit_objects += 1
        return self._new(sc, m, 1)[0]

    def _block_of(self, sc: Scene, m: Mention) -> int:
        if m.block in (None, "này"):
            return self.cur if self.cur is not None else max(len(sc.blocks) - 1, 0)
        return sc.block_index(m.block)

    def _pron_obj(self, text: str = "nó") -> Obj | None:
        policy = self.this_policy if text == "cái này" and self.this_policy else self.pronoun
        if policy == "last_new":
            return self.last_new or self.last_subject
        if policy == "last_mentioned":
            return self.last_mentioned or self.last_subject or self.last_new
        return self.last_subject or self.last_new

    def parse(self, text: str) -> tuple[Scene, ParseStats]:
        sc = Scene()
        self.stats = ParseStats()
        self.cur: int | None = None
        self.last_new: Obj | None = None
        self.last_subject: Obj | None = None
        self.last_mentioned: Obj | None = None
        self.last_block: int | None = None
        for raw in re.split(r"(?<=\.)\s+", text.strip()):
            s = raw.strip().rstrip(".").strip().lower()
            if not s:
                continue
            self.stats.sentences += 1
            for d in DISCOURSE:
                if s.startswith(d):
                    s = s[len(d):]
            if s.startswith("và "):
                s = s[3:]
            if not self._sentence(sc, s):
                self.stats.unparsed.append(raw)
        if not sc.blocks:
            sc.blocks = ["A"]
        return sc, self.stats

    def _sentence(self, sc: Scene, s: str) -> bool:
        m = re.match(r"^(?:chúng ta )?có (một|hai|ba) khối(?: tên là| gọi là)?(?:,)?(?P<names>.*)$", s)
        names = re.findall(r"\b([a-c])\b", s)
        if m or re.match(r"^chúng ta gọi (?:chúng|nó) là", s) or re.match(r"^(?:đó|nó) là khối", s):
            for x in names:
                sc.block_index(x)
            if len(sc.blocks) == 1:
                self.cur = 0
            return True
        m = re.search(r"(?:(?:chúng ta )?có (?:thêm )?(?:một )?khối (?:(?:tên là|gọi là) )?|\blà khối )([a-c])\b", s)
        if m:
            x = sc.block_index(m.group(1))
            self.cur, self.last_block = x, x
            pre, post = s[: m.start()], s[m.end():]
            inner = ""
            if "trong đó" in post:
                post, _, inner = post.partition("trong đó")
            elif re.search(r"\bchứa\b", post):
                post, _, inner = post.partition("chứa")
            for part, inverted in ((pre, True), (post, False)):
                pend: list[str] = []
                got = False
                for tk in tokenize(part):
                    if tk.kind == "rel":
                        if got and self.block_clauses:
                            pend, got = [], False
                        pend.append(REL_OF[tk.text])
                    elif tk.kind == "block":
                        y = self._block_of(sc, tk)
                        for r in pend:
                            sc.add_block_rel(x, y, r)
                        got = True
            if inner:
                inner = re.sub(r"\s*(?:ở )?trong (?:nó|khối này)\s*$", "", inner.strip())
                self._objects_in(sc, inner)
            return True
        m = re.match(r"^khối ([a-c]) (?:cũng )?(?:chứa|có) (.+)$", s)
        if m:
            self.cur = sc.block_index(m.group(1))
            return self._objects_in(sc, m.group(2))
        m = re.match(r"^(?:nó|khối này) (?:cũng )?(?:chứa|có) (.+)$", s)
        if m:
            if self.cur is None:
                self.cur = self.last_block if self.last_block is not None else 0
            return self._objects_in(sc, m.group(1))
        m = re.match(r"^(?:có thêm |có )?(.+?) (?:thêm )?(?:ở )?trong (khối ([a-c])|khối này|nó|một khối)$", s)
        if m and OBJ_RE.search(m.group(1)) and not REL_RE.search(m.group(1)):
            if m.group(3):
                self.cur = sc.block_index(m.group(3))
            return self._objects_in(sc, m.group(1), force_new=True)
        return self._relations(sc, s)

    def _objects_in(self, sc: Scene, rest: str, force_new: bool = False) -> bool:
        toks = [t for t in tokenize(rest) if t.kind in ("obj", "newobj")]
        if not toks:
            return False
        for t in toks:
            added = self._new(sc, t)
        if self.contain_subject == "all" or (self.contain_subject == "added" and force_new):
            self.last_subject = added[-1]
        return True

    def _relations(self, sc: Scene, s: str) -> bool:
        toks = tokenize(s)
        toks = [t for t in toks if t.kind != "co"] if not s.startswith("ở") and not s.startswith("chạm vào") else toks
        toks_all = toks
        toks = [t for t in toks if t.kind != "conj"] if toks and toks[0].kind == "rel" else toks
        if not toks:
            return False
        if toks[0].kind == "rel":
            if not any(t.kind == "co" for t in toks):
                return False
            k = max(i for i, t in enumerate(toks) if t.kind == "co")
            left, right = toks[:k], [t for t in toks[k + 1:] if t.kind != "co"]
            rels = [REL_OF[t.text] for t in left if t.kind == "rel"]
            targets = [t for t in left if t.kind in ("obj", "newobj", "pron", "block")]
            subj_toks = [t for t in right if t.kind in ("obj", "newobj", "pron")]
            if not rels or not targets or not subj_toks:
                return False
            if self.inverted_relclause:
                k_all = max(i for i, t in enumerate(toks_all) if t.kind == "co")
                return self._inverted_groups(sc, [t for t in toks_all[:k_all] if t.kind != "co"], subj_toks)
            tgt_objs = [self._entity(sc, t) for t in targets]
            subjects = []
            for t in subj_toks:
                subjects += self._subject_objs(sc, t)
            for so in subjects:
                for to in tgt_objs:
                    if isinstance(to, Obj):
                        for r in rels:
                            sc.add_obj_rel(so.oid, to.oid, r)
            if subjects:
                self.last_subject = subjects[-1]
                self.last_mentioned = tgt_objs[-1] if tgt_objs and isinstance(tgt_objs[-1], Obj) else subjects[-1]
            return True
        toks = [t for t in toks_all if t.kind != "co"]
        subj = toks[0]
        rest = toks[1:]
        block_mode = subj.kind == "block" or (subj.kind == "pron" and any(t.kind == "block" for t in rest)
                                             and not any(t.kind in ("obj", "newobj") for t in rest))
        if block_mode:
            b1 = self._block_of(sc, subj) if subj.kind == "block" else (self.last_block if self.last_block is not None else self._block_of(sc, subj))
            self._focus = None
            any_rel = self._block_clauses(sc, b1, rest) if self.block_clauses else self._block_flat(sc, b1, rest)
            self.last_block = b1
            self.cur = b1
            if self.pron_land_keeps_focus and subj.kind == "block" and any(t.kind == "pron" for t in rest) and self._focus is not None:
                self.cur = self.last_block = self._focus
            return any_rel
        subjects = self._subject_objs(sc, subj)
        if not subjects:
            return False
        owners = subjects
        pending, got, any_rel = [], False, False
        mentioned = None
        sep: str | None = None
        for t in rest:
            if t.kind == "conj":
                sep = t.text if sep is None else sep
                continue
            if t.kind == "edge":
                for so in owners:
                    so.edges.add(t.edge)
                any_rel = True
                pending, got = [], False
            elif t.kind == "rel":
                if got:
                    rel_clause = mentioned is not None and (
                        (self.relclause == "nosep" and sep is None)
                        or (self.relclause == "comma" and sep in (None, ","))
                        or (self.relclause == "all"))
                    owners = [mentioned] if rel_clause else subjects
                    pending, got = [], False
                pending.append(REL_OF[t.text])
            elif t.kind in ("obj", "newobj", "pron"):
                to = self._entity(sc, t)
                if isinstance(to, Obj):
                    for so in owners:
                        for r in pending:
                            sc.add_obj_rel(so.oid, to.oid, r)
                    any_rel = any_rel or bool(pending)
                    mentioned = to
                got = True
            elif t.kind == "block":
                got = True
            sep = None
        self.last_subject = subjects[-1]
        self.last_mentioned = mentioned or subjects[-1]
        return any_rel

    def _inverted_groups(self, sc: Scene, left: list[Mention], subj_toks: list[Mention]) -> bool:
        groups: list[tuple[list[str], list, Any]] = []
        last_land, sep = None, False
        for t in left:
            if t.kind == "conj":
                sep = True
                continue
            if t.kind == "rel":
                if not groups or groups[-1][1]:
                    owner = last_land if (last_land is not None and not sep) else None
                    groups.append(([], [], owner))
                groups[-1][0].append(REL_OF[t.text])
            elif t.kind in ("obj", "newobj", "pron", "block") and groups:
                e = self._entity(sc, t)
                groups[-1][1].append(e)
                last_land = e if isinstance(e, Obj) else None
            sep = False
        subjects: list[Obj] = []
        for t in subj_toks:
            subjects += self._subject_objs(sc, t)
        if not subjects:
            return False
        for rels, lands, owner in groups:
            for so in ([owner] if isinstance(owner, Obj) else subjects):
                for to in lands:
                    if isinstance(to, Obj):
                        for r in rels:
                            sc.add_obj_rel(so.oid, to.oid, r)
        self.last_subject = subjects[-1]
        first = next((x for g in groups for x in g[1] if isinstance(x, Obj)), None)
        self.last_mentioned = first or subjects[-1]
        return True

    def _pron_block(self, parsed: list, clauses: list, n: int, b1: int) -> int:
        if not n:
            for b in (self.cur, self.last_block):
                if b is not None and b != b1:
                    self._focus = b
                    return b
            return b1
        if self.block_pron_land == "prev_land":
            lands = [x for _, g in parsed[n - 1][1:] for x in g[1]] + [x for g in parsed[n - 1][1] for x in g[1]]
            if lands:
                return lands[-1]
        return clauses[n - 1][0]

    def _block_flat(self, sc: Scene, b1: int, rest: list[Mention]) -> bool:
        pending: list[str] = []
        got, any_rel = False, False
        for t in [x for x in rest if x.kind != "conj"]:
            if t.kind == "rel":
                if got:
                    pending, got = [], False
                pending.append(REL_OF[t.text])
            elif t.kind == "block":
                b2 = self._block_of(sc, t)
                for r in pending:
                    sc.add_block_rel(b1, b2, r)
                    any_rel = True
                got = True
        return any_rel or bool(pending)

    def _block_clauses(self, sc: Scene, b1: int, rest: list[Mention]) -> bool:
        clauses: list[tuple[int, list[Mention]]] = [(b1, [])]
        i = 0
        while i < len(rest):
            t = rest[i]
            if (t.kind == "conj" and i + 2 < len(rest) and rest[i + 1].kind in ("block", "pron")
                    and rest[i + 2].kind == "rel"):
                s = rest[i + 1]
                clauses.append((self._block_of(sc, s) if s.kind == "block" else b1, []))
                i += 2
                continue
            clauses[-1][1].append(t)
            i += 1
        parsed: list[tuple[int, list[tuple[list[str], list[int]]]]] = []
        for n, (subj_b, toks) in enumerate(clauses):
            groups: list[tuple[list[str], list[int]]] = []
            for t in toks:
                if t.kind == "conj":
                    continue
                if t.kind == "rel":
                    if not groups or groups[-1][1]:
                        groups.append(([], []))
                    groups[-1][0].append(REL_OF[t.text])
                elif t.kind in ("block", "pron") and groups:
                    land = self._block_of(sc, t) if t.kind == "block" else self._pron_block(parsed, clauses, n, b1)
                    groups[-1][1].append(land)
            parsed.append((subj_b, groups))
        any_rel = False
        for n, (subj_b, groups) in enumerate(parsed):
            for rels, lands in groups:
                if not lands:
                    nxt = next((g[1] for _, gs in parsed[n + 1:] for g in gs if g[1]), [])
                    lands = nxt[-1:]
                for land in lands:
                    for r in rels:
                        if land != subj_b:
                            sc.add_block_rel(subj_b, land, r)
                            any_rel = True
        return any_rel

    def _subject_objs(self, sc: Scene, t: Mention) -> list[Obj]:
        if t.kind == "newobj":
            return self._new(sc, t)
        if t.kind == "obj":
            return [self._resolve(sc, t)]
        if t.kind == "pron":
            o = self._pron_obj(t.text)
            return [o] if o else []
        return []

    def _entity(self, sc: Scene, t: Mention):
        if t.kind == "newobj":
            return self._new(sc, t, 1)[0]
        if t.kind == "obj":
            return self._resolve(sc, t)
        if t.kind == "pron":
            return self._pron_obj(t.text)
        if t.kind == "block":
            return self._block_of(sc, t)
        return None


PARSER_V1 = {"block_clauses": False, "contain_subject": "none", "inverted_relclause": False, "pron_land_keeps_focus": False}


def parse_story(text: str, pronoun: str = "last_subject", relclause: str = "nosep", **opts) -> tuple[Scene, ParseStats]:
    return StoryParser(pronoun, relclause, **opts).parse(text)
