from __future__ import annotations

import re

HEADS = {"hình tam giác": "triangle", "hình tròn": "circle", "hình vuông": "square",
         "hình": None, "vật thể": None, "vật": None}
SIZES = {"nhỏ": "small", "vừa": "medium", "lớn": "large"}
COLORS = {"vàng": "yellow", "đen": "black", "xanh": "blue"}
QUANTITIES = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6}

REL_PHRASES = [
    ("ở bên trái", "left"), ("ở bên phải", "right"),
    ("ở phía trên", "above"), ("ở bên trên", "above"),
    ("ở phía dưới", "below"), ("ở bên dưới", "below"),
    ("ở gần", "near"), ("ở xa", "far"), ("chạm vào", "touching"),
]
EDGES = {"dưới": "bottom", "trên": "top", "trái": "left", "phải": "right"}

HEAD_RE = r"(?:hình tam giác|hình tròn|hình vuông|hình|vật thể|vật)"
QTY_RE = r"(?:một|hai|ba|bốn|năm|sáu)"
OBJ_RE = re.compile(
    rf"(?:(?P<qty>{QTY_RE}) )?(?:thêm )?(?P<head>{HEAD_RE})(?: (?P<size>nhỏ|vừa|lớn))?"
    r"(?: màu (?P<color>vàng|đen|xanh))?(?: số (?P<num>\d+))?")
REL_RE = re.compile("|".join(re.escape(p) for p, _ in REL_PHRASES))
REL_OF = dict(REL_PHRASES)
EDGE_RE = re.compile(r"chạm vào cạnh (?P<edge>dưới|trên|trái|phải) của (?:khối này|một khối|khối (?P<block>[a-c])|nó)")
DISCOURSE = ("cuối cùng, ", "sau đó, ", "ngoài ra, ")
