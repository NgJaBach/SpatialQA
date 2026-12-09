from __future__ import annotations

from dataclasses import dataclass, field

DIRECTIONAL = ("left", "right", "above", "below")
SYMMETRIC = ("near", "far", "touching")
RELATIONS = DIRECTIONAL + SYMMETRIC
REVERSE = {"left": "right", "right": "left", "above": "below", "below": "above",
           "near": "near", "far": "far", "touching": "touching"}
FR_INDEX = {"left": 0, "right": 1, "above": 2, "below": 3, "near": 4, "far": 5, "touching": 6, "DK": 7}


def reverse(r: str) -> str:
    return REVERSE.get(r, r)


@dataclass
class Obj:
    oid: int
    block: int
    head: str
    size: str | None
    color: str | None
    edges: set[str] = field(default_factory=set)

    def attrs(self) -> tuple:
        return (self.head, self.size, self.color)


@dataclass
class Scene:
    blocks: list[str] = field(default_factory=list)
    block_rels: list[tuple[int, int, str]] = field(default_factory=list)
    objects: list[Obj] = field(default_factory=list)
    obj_rels: list[tuple[int, int, str]] = field(default_factory=list)
    cross_block_far: bool = False

    def block_index(self, name: str) -> int:
        name = name.upper()
        if name not in self.blocks:
            self.blocks.append(name)
        return self.blocks.index(name)

    def add_object(self, block: int, head: str, size: str | None, color: str | None) -> Obj:
        o = Obj(len(self.objects), block, head, size, color)
        self.objects.append(o)
        return o

    def add_obj_rel(self, a: int, b: int, rel: str) -> None:
        if a != b and (a, b, rel) not in self.obj_rels:
            self.obj_rels.append((a, b, rel))

    def add_block_rel(self, a: int, b: int, rel: str) -> None:
        if a != b and (a, b, rel) not in self.block_rels:
            self.block_rels.append((a, b, rel))

    def in_block(self, b: int) -> list[Obj]:
        return [o for o in self.objects if o.block == b]

    def twins(self, o: Obj) -> int:
        return sum(1 for x in self.in_block(o.block) if x.attrs() == o.attrs())

    def number_of(self, o: Obj) -> int:
        same = [x for x in self.in_block(o.block) if x.attrs() == o.attrs()]
        return same.index(o) + 1

    def block_rel(self, s1: int, s2: int) -> list[str]:
        answer: list[str] = []
        rels = ["", ""]
        direct = False
        for a, b, r in self.block_rels:
            pair = (a, b)
            if s1 in pair and s2 in pair:
                direct = True
                if pair == (s1, s2):
                    answer.append(r)
                    break
                if pair == (s2, s1):
                    answer.append(reverse(r))
                    break
            elif s1 in pair:
                rels[0] = r if s1 == a else reverse(r)
            elif s2 in pair:
                rels[1] = r if s2 == b else reverse(r)
        if rels[0] and rels[1]:
            answer.append(rels[0] if rels[0] == rels[1] else "DK")
        return answer

    def _search_two(self, o1: int, o2: int) -> list[str]:
        rels: list[str] = []
        for a, b, r in self.obj_rels:
            if (a, b) == (o1, o2):
                if r not in rels:
                    rels.append(r)
            elif (a, b) == (o2, o1):
                if reverse(r) not in rels:
                    rels.append(reverse(r))
        e1, e2 = self.objects[o1].edges, self.objects[o2].edges
        for mine, theirs, rel in (("top", "bottom", "above"), ("bottom", "top", "below"),
                                  ("right", "left", "right"), ("left", "right", "left")):
            if mine in e1 and theirs in e2:
                for x in ("far", rel):
                    if x not in rels:
                        rels.append(x)
        return rels

    @staticmethod
    def _transitivity(r1s: list[str], r2s: list[str]) -> list[str]:
        out = []
        for r1 in r1s:
            for r2 in r2s:
                if r1 == r2:
                    out.append(r2 if r1 in DIRECTIONAL else "DK")
                elif r1 == reverse(r2):
                    out.append("DK")
        return out

    def _find_two(self, o1: int, o2: int, visited: list[int]) -> list[str]:
        rels = self._search_two(o1, o2)
        if o1 not in visited:
            visited.append(o1)
        block = self.objects[o1].block
        others = [o.oid for o in self.in_block(block) if o.oid not in visited and o.oid != o2]
        for o in others:
            r1 = self._search_two(o1, o)
            if r1:
                r2 = self._find_two(o, o2, visited)
                if r2:
                    rels += self._transitivity(r1, r2)
        out = [r for r in rels if r != "DK"]
        return out if rels else ["DK"]

    def obj_rels_inferred(self, o1: int, o2: int) -> list[str]:
        out = self._find_two(o1, o2, [])
        return out if out else ["DK"]

    def rels(self, o1: int, o2: int) -> list[str]:
        a, b = self.objects[o1], self.objects[o2]
        if a.block != b.block:
            out = self.block_rel(a.block, b.block)
            if self.cross_block_far and "far" not in out:
                out = [r for r in out if r != "DK"] + ["far"]
            return out
        if o1 == o2:
            return ["NaN"]
        return self.obj_rels_inferred(o1, o2)
