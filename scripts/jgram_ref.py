#!/usr/bin/env python3
"""Reference model of the engine's structured-output grammar (aarch64/jgram.s,
shared/jgram.asm): a JSON Schema subset compiled into a byte matcher, and the
token mask it gives over a vocabulary. Same rules, limits and error messages
as the assembly; scripts/test_jgram.py runs both and compares.

The matcher is a stack of frames, one per JSON value being written. A byte
moves the top frame on, pushes a child (a value starts), pops the top (a
value ends; numbers and bare literals end at the byte after them, which then
goes to the parent), or is refused. A token is allowed when every one of its
bytes is accepted in turn. See docs/STRUCTURED.md.
"""

import sys

# ---- limits (as the assembly) ----
MAX_SCHEMA = 16384          # schema bytes
MAX_DOM_DEPTH = 32          # nesting of the schema document
MAX_DEPTH = 64              # frames: nesting of the JSON written
WS_INDENT = 20              # whitespace in a gap of the JSON: nothing, one
                            # space, or a newline and up to 20 spaces / tabs
MAX_PROPS = 64
MAX_ENUM = 1024
MAX_BRANCH = 16
MAX_POS = 64                # pattern character positions
MAX_RXDEPTH = 32            # pattern groups inside each other
MAX_PATTERNS = 64           # "pattern" and "format" in one schema
MAX_NEST = 64               # schemas inside each other, across "$ref"
MAX_DEFER = 64              # anyOf nodes with a branch in recursion
MAX_DEFS = 128              # definitions, the root included
MAX_TOKLEN = 255
NUM_FRAC = 6                # "number": decimals
NUM_INT = 12                # "number": integer digits
INT_DIG = 18                # "integer": digits
MAXMAG = 10 ** 18 - 1
NOLIMIT = 0xFFFFFFFF

# node kinds
K_OBJ, K_ARR, K_STR, K_NUM, K_LIT, K_ANYOF, K_REF = 1, 2, 3, 4, 5, 6, 7
# first-byte classes
C_OBJ, C_ARR, C_STR, C_NUM, C_TRUE, C_FALSE, C_NULL = 1, 2, 4, 8, 16, 32, 64
C_ALL = 127

WS = b" \t\n\r"


def byte_class(b):
    if b == 0x7B:
        return C_OBJ
    if b == 0x5B:
        return C_ARR
    if b == 0x22:
        return C_STR
    if b == 0x2D or 0x30 <= b <= 0x39:
        return C_NUM
    if b == 0x74:
        return C_TRUE
    if b == 0x66:
        return C_FALSE
    if b == 0x6E:
        return C_NULL
    return 0


class SchemaError(Exception):
    pass


# ============================================================================
# The schema text: strict JSON, raw spans kept
# ============================================================================
D_OBJ, D_ARR, D_STR, D_NUM, D_TRUE, D_FALSE, D_NULL = 1, 2, 3, 4, 5, 6, 7


class Dom:
    __slots__ = ("t", "start", "end", "kids", "keys")

    def __init__(self, t, start):
        self.t, self.start, self.end, self.kids, self.keys = t, start, start, [], []


def is_hex(c):
    return 0x30 <= c <= 0x39 or 0x41 <= c <= 0x46 or 0x61 <= c <= 0x66


def parse_json(src):
    n = len(src)
    pos = [0]
    bad = SchemaError("schema is not valid JSON")

    def ws():
        while pos[0] < n and src[pos[0]] in WS:
            pos[0] += 1

    def string():
        i = pos[0]
        if i >= n or src[i] != 0x22:
            raise bad
        i += 1
        while True:
            if i >= n:
                raise bad
            c = src[i]
            i += 1
            if c == 0x22:
                break
            if c < 0x20:
                raise bad
            if c == 0x5C:
                if i >= n:
                    raise bad
                e = src[i]
                i += 1
                if e == 0x75:
                    for _ in range(4):
                        if i >= n or not is_hex(src[i]):
                            raise bad
                        i += 1
                elif e not in b'"\\/bfnrt':
                    raise bad
        d = Dom(D_STR, pos[0])
        pos[0] = i
        d.end = i
        return d

    def digits():
        i = pos[0]
        if i >= n or not (0x30 <= src[i] <= 0x39):
            raise bad
        while i < n and 0x30 <= src[i] <= 0x39:
            i += 1
        pos[0] = i

    def number():
        d = Dom(D_NUM, pos[0])
        if pos[0] < n and src[pos[0]] == 0x2D:
            pos[0] += 1
        if pos[0] >= n:
            raise bad
        if src[pos[0]] == 0x30:
            pos[0] += 1
        else:
            digits()
        if pos[0] < n and src[pos[0]] == 0x2E:
            pos[0] += 1
            digits()
        if pos[0] < n and src[pos[0]] in b"eE":
            pos[0] += 1
            if pos[0] >= n:
                raise bad
            if src[pos[0]] in b"+-":
                pos[0] += 1
            digits()
        d.end = pos[0]
        return d

    def word(w, t):
        if src[pos[0]:pos[0] + len(w)] != w:
            raise bad
        d = Dom(t, pos[0])
        pos[0] += len(w)
        d.end = pos[0]
        return d

    def value(depth):
        if depth > MAX_DOM_DEPTH:
            raise SchemaError("schema nested too deeply")
        ws()
        if pos[0] >= n:
            raise bad
        c = src[pos[0]]
        if c == 0x7B or c == 0x5B:
            d = Dom(D_OBJ if c == 0x7B else D_ARR, pos[0])
            close = 0x7D if c == 0x7B else 0x5D
            pos[0] += 1
            ws()
            if pos[0] < n and src[pos[0]] == close:
                pos[0] += 1
                d.end = pos[0]
                return d
            while True:
                if c == 0x7B:
                    ws()
                    k = string()
                    ws()
                    if pos[0] >= n or src[pos[0]] != 0x3A:
                        raise bad
                    pos[0] += 1
                    v = value(depth + 1)
                    d.keys.append(k)
                    d.kids.append(v)
                else:
                    d.kids.append(value(depth + 1))
                ws()
                if pos[0] >= n:
                    raise bad
                x = src[pos[0]]
                pos[0] += 1
                if x == 0x2C:
                    continue
                if x == close:
                    break
                raise bad
            d.end = pos[0]
            return d
        if c == 0x22:
            return string()
        if c == 0x2D or 0x30 <= c <= 0x39:
            return number()
        if c == 0x74:
            return word(b"true", D_TRUE)
        if c == 0x66:
            return word(b"false", D_FALSE)
        if c == 0x6E:
            return word(b"null", D_NULL)
        raise bad

    d = value(1)
    ws()
    if pos[0] != n:
        raise bad
    return d


def unescape(raw):
    """JSON string token (quotes included) -> bytes; a \\u escape above 0x7F
    gives 0x80 (the patterns take ASCII alone)"""
    out = bytearray()
    i = 1
    while i < len(raw) - 1:
        c = raw[i]
        if c == 0x5C:
            e = raw[i + 1]
            if e == 0x75:
                v = int(raw[i + 2:i + 6], 16)
                out.append(v if v < 0x80 else 0x80)
                i += 6
                continue
            out.append({0x62: 8, 0x66: 12, 0x6E: 10, 0x72: 13, 0x74: 9}.get(e, e))
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out)


# ============================================================================
# Patterns ("pattern", "format"): Glushkov automaton over at most 64
# character positions. A position's class: 128 ASCII bits + "non-ASCII".
# ============================================================================
CHARSET_OK = (sum(1 << c for c in range(0x20, 0x80)) & ~(1 << 0x22) & ~(1 << 0x5C))
ALL128 = (1 << 128) - 1
CL_DIGIT = sum(1 << c for c in range(0x30, 0x3A))
CL_WORD = CL_DIGIT | sum(1 << c for c in range(0x41, 0x5B)) | sum(1 << c for c in range(0x61, 0x7B)) | (1 << 0x5F)
CL_SPACE = sum(1 << c for c in (0x20, 0x09, 0x0A, 0x0B, 0x0C, 0x0D))

FORMATS = {
    b"date": rb"^\d{4}-\d{2}-\d{2}$",
    b"time": rb"^\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})?$",
    b"date-time": rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?(Z|[+-]\d{2}:\d{2})$",
    b"uuid": rb"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$",
    b"email": rb"^[^@\s]+@[^@\s]+\.[^@\s]+$",
}


class Regex:
    def __init__(self):
        self.npos = 0
        self.cls = []
        self.nonascii = 0
        self.follow = []
        self.first = 0
        self.last = 0
        self.nullable = False


def compile_pattern(p):
    def err(msg):
        raise SchemaError("pattern: " + msg)

    for c in p:
        if c >= 0x80:
            err("only ASCII characters are supported")
    rx = Regex()
    n = len(p)
    i0, n0 = 0, n
    anc_s = n > 0 and p[0] == 0x5E
    if anc_s:
        i0 = 1
    anc_e = False
    if n0 > i0 and p[n0 - 1] == 0x24:
        k, bs = n0 - 2, 0
        while k >= i0 and p[k] == 0x5C:
            bs += 1
            k -= 1
        if bs % 2 == 0:
            anc_e = True
            n0 -= 1

    def bad(at):
        err("unsupported syntax at offset %d" % at)

    def newpos(cl, nonascii):
        if rx.npos >= MAX_POS:
            err("too complex (at most 64 character positions)")
        if (cl & CHARSET_OK) == 0 and not nonascii:
            err("matches no character a JSON string can hold")
        k = rx.npos
        rx.npos += 1
        rx.cls.append(cl & CHARSET_OK)
        rx.follow.append(0)
        if nonascii:
            rx.nonascii |= 1 << k
        b = 1 << k
        return (b, b, False)

    def link(lastset, firstset):
        k = 0
        while lastset:
            if lastset & 1:
                rx.follow[k] |= firstset
            lastset >>= 1
            k += 1

    def concat(a, b):
        link(a[1], b[0])
        return (a[0] | (b[0] if a[2] else 0), b[1] | (a[1] if b[2] else 0), a[2] and b[2])

    EMPTY = (0, 0, True)

    def esc_class(e):
        if e == 0x64:
            return CL_DIGIT, False
        if e == 0x44:
            return ALL128 & ~CL_DIGIT, True
        if e == 0x77:
            return CL_WORD, False
        if e == 0x57:
            return ALL128 & ~CL_WORD, True
        if e == 0x73:
            return CL_SPACE, False
        if e == 0x53:
            return ALL128 & ~CL_SPACE, True
        return None

    def esc_char(e, at):
        m = {0x6E: 10, 0x72: 13, 0x74: 9, 0x66: 12, 0x76: 11}
        if e in m:
            return m[e]
        if (0x21 <= e <= 0x2F) or (0x3A <= e <= 0x40) or (0x5B <= e <= 0x60) or (0x7B <= e <= 0x7E):
            return e
        bad(at)

    def parse_class(i):
        neg = False
        if i < n0 and p[i] == 0x5E:
            neg = True
            i += 1
        cl = 0
        first = True
        while True:
            if i >= n0:
                bad(i)
            c = p[i]
            if c == 0x5D and not first:
                i += 1
                break
            first = False
            if c == 0x5C:
                if i + 1 >= n0:
                    bad(i)
                e = p[i + 1]
                ec = esc_class(e)
                if ec is not None:
                    cl |= ec[0]
                    i += 2
                    continue
                lo = esc_char(e, i)
                i += 2
            else:
                lo = c
                i += 1
            if i + 1 < n0 and p[i] == 0x2D and p[i + 1] != 0x5D:
                c2 = p[i + 1]
                if c2 == 0x5C:
                    if i + 2 >= n0:
                        bad(i)
                    if esc_class(p[i + 2]) is not None:
                        bad(i)
                    hi = esc_char(p[i + 2], i + 1)
                    i += 3
                else:
                    hi = c2
                    i += 2
                if hi < lo:
                    bad(i)
                for ch in range(lo, hi + 1):
                    cl |= 1 << ch
            else:
                cl |= 1 << lo
        if neg:
            return (ALL128 & ~cl), True, i
        return cl, False, i

    depth = [0]

    def parse_atom(i):
        c = p[i]
        if c == 0x28:
            j = i + 1
            if j + 1 < n0 and p[j] == 0x3F and p[j + 1] == 0x3A:
                j += 2
            elif j < n0 and p[j] == 0x3F:
                bad(j)
            depth[0] += 1
            if depth[0] > MAX_RXDEPTH:
                err("groups nested too deeply (at most %d)" % MAX_RXDEPTH)
            f, j = parse_alt(j)
            depth[0] -= 1
            if j >= n0 or p[j] != 0x29:
                bad(j)
            return f, j + 1
        if c == 0x5B:
            cl, na, j = parse_class(i + 1)
            return newpos(cl, na), j
        if c == 0x2E:
            return newpos(ALL128, True), i + 1
        if c == 0x5C:
            if i + 1 >= n0:
                bad(i)
            e = p[i + 1]
            ec = esc_class(e)
            if ec is not None:
                return newpos(ec[0], ec[1]), i + 2
            return newpos(1 << esc_char(e, i), False), i + 2
        if c in b")*+?{}|^$]":
            bad(i)
        return newpos(1 << c, False), i + 1

    def read_int(i):
        v, s = 0, i
        while i < n0 and 0x30 <= p[i] <= 0x39:
            v = v * 10 + p[i] - 0x30
            if v > 1000:
                bad(s)
            i += 1
        if i == s:
            return None, i
        return v, i

    def parse_seq(i):
        f = EMPTY
        while i < n0 and p[i] not in b"|)":
            s = i
            np0 = rx.npos
            a, j = parse_atom(i)
            if j < n0 and p[j] in b"*+?{":
                q = p[j]
                if q == 0x7B:
                    lo, k = read_int(j + 1)
                    if lo is None:
                        bad(j)
                    hi = lo
                    if k < n0 and p[k] == 0x2C:
                        hi, k = read_int(k + 1)
                        if hi is None:
                            hi = -1
                        elif hi < lo:
                            bad(j)
                    if k >= n0 or p[k] != 0x7D:
                        bad(j)
                    j = k + 1
                elif q == 0x2A:
                    lo, hi = 0, -1
                    j += 1
                elif q == 0x2B:
                    lo, hi = 1, -1
                    j += 1
                else:
                    lo, hi = 0, 1
                    j += 1
                if j < n0 and p[j] == 0x3F:      # lazy: the same language
                    j += 1
                if j < n0 and p[j] in b"*+{":
                    bad(j)
                # lo copies (the last one looping when unbounded), then
                # hi - lo optional copies, or one starred copy for {0,}. A
                # copy after the first is the atom parsed again (fresh
                # positions); {0}: the first copy's positions stay unreachable.
                # An atom without positions (an empty group) matches only the
                # empty text however often it repeats: it stays as it is, so
                # every copy costs at least one of the 64 positions.
                if rx.npos == np0:
                    f = concat(f, a)
                    i = j
                    continue
                if hi == -1:
                    total = lo if lo > 0 else 1
                else:
                    total = hi
                frag = EMPTY
                for c in range(total):
                    x = a if c == 0 else parse_atom(s)[0]
                    if c < lo:
                        if hi == -1 and c == lo - 1:
                            link(x[1], x[0])
                        frag = concat(frag, x)
                    else:
                        if hi == -1:
                            link(x[1], x[0])
                        frag = concat(frag, (x[0], x[1], True))
                a = frag
            f = concat(f, a)
            i = j
        return f, i

    def parse_alt(i):
        f, i = parse_seq(i)
        while i < n0 and p[i] == 0x7C:
            g, i = parse_seq(i + 1)
            f = (f[0] | g[0], f[1] | g[1], f[2] or g[2])
        return f, i

    pre = None
    if not anc_s:
        pre = newpos(ALL128, True)
        link(pre[1], pre[0])
        pre = (pre[0], pre[1], True)
    f, i = parse_alt(i0)
    if i != n0:
        bad(i)
    if pre is not None:
        f = concat(pre, f)
    if not anc_e:
        post = newpos(ALL128, True)
        link(post[1], post[0])
        f = concat(f, (post[0], post[1], True))
    rx.first, rx.last, rx.nullable = f[0], f[1], f[2]
    return rx


def rx_step(rx, state, ch):
    """ch: an ASCII byte, or 0x80 for a non-ASCII character -> next state, 0: refused"""
    if state == 0:
        cand = rx.first
    else:
        cand = 0
        s, k = state, 0
        while s:
            if s & 1:
                cand |= rx.follow[k]
            s >>= 1
            k += 1
    out, k = 0, 0
    while cand:
        if cand & 1:
            if ch >= 0x80:
                if (rx.nonascii >> k) & 1:
                    out |= 1 << k
            elif (rx.cls[k] >> ch) & 1:
                out |= 1 << k
        cand >>= 1
        k += 1
    return out


def rx_accepts(rx, state):
    return rx.nullable if state == 0 else (state & rx.last) != 0


# ============================================================================
# Compiler
# ============================================================================
class Node:
    pass


def mk(kind, **kw):
    n = Node()
    n.kind = kind
    n.cls = 0
    for k, v in kw.items():
        setattr(n, k, v)
    return n


ANNOT = {b"description", b"title", b"$schema", b"$id", b"$comment", b"default", b"examples",
         b"deprecated", b"readOnly", b"writeOnly"}
HANDLED = {b"type", b"properties", b"required", b"additionalProperties", b"items", b"minItems",
           b"maxItems", b"minLength", b"maxLength", b"pattern", b"format", b"enum", b"const",
           b"minimum", b"maximum", b"exclusiveMinimum", b"exclusiveMaximum", b"anyOf", b"oneOf",
           b"allOf", b"$ref", b"$defs", b"definitions", b"uniqueItems"}
TYPES = [b"object", b"array", b"string", b"number", b"integer", b"boolean", b"null"]


def lit_cls(lits):
    c = 0
    for l in lits:
        c |= byte_class(l[0])
    return c


class Compiler:
    def __init__(self, src):
        self.src = src
        self.path = []
        self.defs = {}       # (kind, name) or None -> [dom, node or None]
        self.anynode = None
        self.deferred = []   # anyOf nodes with a branch in recursion
        self.nest = 0        # compile() calls open
        self.npat = 0        # patterns compiled

    def raw(self, d):
        return self.src[d.start:d.end]

    def err(self, msg):
        p = b"schema"
        for seg in self.path:
            p += b"/" + seg
        raise SchemaError(p.decode("latin1") + ": " + msg)

    def any_node(self):
        if self.anynode is None:
            a = mk(K_ANYOF, br=[])
            self.anynode = a
            gstr = mk(K_STR, minlen=0, maxlen=NOLIMIT, rx=None)
            gstr.cls = C_STR
            gobj = mk(K_OBJ, anykeys=True, props=[], req=0, keynode=gstr, valnode=a)
            gobj.cls = C_OBJ
            garr = mk(K_ARR, item=a, mn=0, mx=NOLIMIT)
            garr.cls = C_ARR
            gnum = mk(K_NUM, isint=False, cap=NUM_INT, F=NUM_FRAC, lo=-MAXMAG, hi=MAXMAG)
            gnum.cls = C_NUM
            glit = mk(K_LIT, lits=[b"false", b"null", b"true"])
            glit.cls = lit_cls(glit.lits)
            a.br = [gobj, garr, gstr, gnum, glit]
            a.cls = C_ALL
        return self.anynode

    def gobj(self):
        return self.any_node().br[0]

    def nonneg(self, d, name):
        r = self.raw(d) if d.t == D_NUM else b""
        if d.t != D_NUM or not r.isdigit() or (len(r) > 1 and r[0] == 0x30) or len(r) > 10 \
                or int(r) > 0xFFFFFFFE:
            self.err('"%s" must be a non-negative integer' % name)
        return int(r)

    def compile(self, d):
        self.nest += 1
        if self.nest > MAX_NEST:
            raise SchemaError("schema nested too deeply")
        r = self.compile1(d)
        self.nest -= 1
        return r

    def compile1(self, d):
        if d.t != D_OBJ:
            self.err("schemas must be objects")
        kw = {}
        for k, v in zip(d.keys, d.kids):
            name = self.raw(k)[1:-1]
            if name in ANNOT:
                continue
            if name not in HANDLED:
                self.err('unsupported keyword "%s"' % name.decode("latin1"))
            kw[name] = v
        others = len([k for k in kw if k not in (b"$defs", b"definitions")])

        if b"$ref" in kw:
            if others > 1:
                self.err('keywords next to "$ref" are not supported')
            return self.ref(kw[b"$ref"])
        if b"allOf" in kw:
            v = kw[b"allOf"]
            if others > 1 or v.t != D_ARR or len(v.kids) != 1:
                self.err('"allOf" is supported with one schema and nothing next to it')
            self.path += [b"allOf", b"0"]
            r = self.compile(v.kids[0])
            del self.path[-2:]
            return r
        for key in (b"anyOf", b"oneOf"):
            if key in kw:
                if others > 1:
                    self.err('keywords next to "%s" are not supported' % key.decode())
                v = kw[key]
                if v.t != D_ARR or not (1 <= len(v.kids) <= MAX_BRANCH):
                    self.err('"%s" must be an array of 1 to %d schemas' % (key.decode(), MAX_BRANCH))
                br = []
                for i, b in enumerate(v.kids):
                    self.path += [key, str(i).encode()]
                    br.append(self.compile(b))
                    del self.path[-2:]
                return self.anyof(br)
        if b"enum" in kw or b"const" in kw:
            if b"enum" in kw and b"const" in kw:
                self.err('use "enum" or "const", not both')
            if b"enum" in kw:
                v = kw[b"enum"]
                if v.t != D_ARR or not (1 <= len(v.kids) <= MAX_ENUM):
                    self.err('"enum" must be an array of 1 to %d values' % MAX_ENUM)
                vals, name = v.kids, "enum"
            else:
                vals, name = [kw[b"const"]], "const"
            lits = []
            for x in vals:
                if x.t in (D_OBJ, D_ARR):
                    self.err('"%s" values must be strings, numbers, booleans or null' % name)
                lits.append(self.raw(x))
            lits.sort()
            n = mk(K_LIT, lits=lits)
            n.cls = lit_cls(lits)
            return n
        if b"type" in kw:
            v = kw[b"type"]
            if v.t == D_STR:
                types = [self.raw(v)[1:-1]]
            elif v.t == D_ARR and 1 <= len(v.kids) <= len(TYPES) and all(k.t == D_STR for k in v.kids):
                types = [self.raw(k)[1:-1] for k in v.kids]
            else:
                self.err('"type" must be a type name or an array of them')
            for t in types:
                if t not in TYPES:
                    self.err('unsupported type "%s"' % t.decode("latin1"))
        elif b"properties" in kw:
            types = [b"object"]
        elif b"items" in kw:
            types = [b"array"]
        else:
            return self.any_node()
        br = [self.typed(t, kw) for t in types]
        if len(br) == 1:
            return br[0]
        return self.anyof(br)

    def anyof(self, br):
        """the branches must differ in the first byte of the value. A branch
        that is a $ref still being compiled (recursion) has no classes yet: the
        check then waits for the end (reported at the root)."""
        if len(br) == 1:
            return br[0]
        n = mk(K_ANYOF, br=br)
        seen = 0
        defer = False
        for b in br:
            if b.kind == K_REF and b.target is None:
                defer = True
                continue
            c = node_cls(b)
            if c & seen:
                self.err("anyOf branches must start with different JSON types")
            seen |= c
        n.cls = seen
        if defer:
            if len(self.deferred) >= MAX_DEFER:
                self.err("too many anyOf with a branch in recursion (at most %d)" % MAX_DEFER)
            self.deferred.append(n)
        return n

    def typed(self, t, kw):
        if t == b"object":
            props = kw.get(b"properties")
            ap = kw.get(b"additionalProperties")
            if props is not None and props.t != D_OBJ:
                self.err('"properties" must be an object')
            if ap is not None and ap.t not in (D_TRUE, D_FALSE, D_OBJ):
                self.err('"additionalProperties" must be a boolean or a schema')
            if props is None or not props.kids:
                if ap is not None and ap.t == D_FALSE:
                    if b"required" in kw:
                        self.check_required(kw[b"required"], [])
                    n = mk(K_OBJ, anykeys=False, props=[], req=0)
                    n.cls = C_OBJ
                    return n
                if b"required" in kw:
                    self.check_required(kw[b"required"], [])
                return self.gobj()
            if ap is not None and ap.t != D_FALSE:
                self.err('"additionalProperties" must be false')
            if len(props.kids) > MAX_PROPS:
                self.err("too many properties (at most %d)" % MAX_PROPS)
            names = [self.raw(k) for k in props.keys]
            req = 0
            if b"required" in kw:
                req = self.check_required(kw[b"required"], names)
            plist = []
            for k, v in zip(props.keys, props.kids):
                self.path += [b"properties", self.raw(k)[1:-1]]
                child = self.compile(v)
                del self.path[-2:]
                plist.append((self.raw(k), child))
            n = mk(K_OBJ, anykeys=False, props=plist, req=req)
            n.cls = C_OBJ
            return n
        if t == b"array":
            it = kw.get(b"items")
            if it is None:
                item = self.any_node()
            else:
                if it.t != D_OBJ:
                    self.err('"items" must be a schema')
                self.path.append(b"items")
                item = self.compile(it)
                self.path.pop()
            mn = self.nonneg(kw[b"minItems"], "minItems") if b"minItems" in kw else 0
            mx = self.nonneg(kw[b"maxItems"], "maxItems") if b"maxItems" in kw else NOLIMIT
            if mn > mx:
                self.err("minItems is greater than maxItems")
            u = kw.get(b"uniqueItems")
            if u is not None and u.t != D_FALSE:
                self.err('"uniqueItems" is not supported')
            n = mk(K_ARR, item=item, mn=mn, mx=mx)
            n.cls = C_ARR
            return n
        if t == b"string":
            mn = self.nonneg(kw[b"minLength"], "minLength") if b"minLength" in kw else 0
            mx = self.nonneg(kw[b"maxLength"], "maxLength") if b"maxLength" in kw else NOLIMIT
            if mn > mx:
                self.err("minLength is greater than maxLength")
            rx = None
            if b"pattern" in kw and b"format" in kw:
                self.err('use "pattern" or "format", not both')
            if b"pattern" in kw:
                v = kw[b"pattern"]
                if v.t != D_STR:
                    self.err('"pattern" must be a string')
                self.count_pattern()
                try:
                    rx = compile_pattern(unescape(self.raw(v)))
                except SchemaError as e:
                    self.err(str(e))
            if b"format" in kw:
                v = kw[b"format"]
                if v.t != D_STR:
                    self.err('"format" must be a string')
                f = self.raw(v)[1:-1]
                if f not in FORMATS:
                    self.err('unsupported format "%s"' % f.decode("latin1"))
                self.count_pattern()
                rx = compile_pattern(FORMATS[f])
            n = mk(K_STR, minlen=mn, maxlen=mx, rx=rx)
            n.cls = C_STR
            return n
        if t in (b"number", b"integer"):
            isint = t == b"integer"
            F = 0 if isint else NUM_FRAC
            cap = INT_DIG if isint else NUM_INT
            lo, hi = -MAXMAG, MAXMAG
            exmin = kw.get(b"exclusiveMinimum")
            exmax = kw.get(b"exclusiveMaximum")
            for key, ex in ((b"exclusiveMinimum", exmin), (b"exclusiveMaximum", exmax)):
                if ex is not None and ex.t not in (D_NUM, D_TRUE, D_FALSE):
                    self.err('"%s" must be a number' % key.decode())
            bmin = exmin is not None and exmin.t == D_TRUE
            bmax = exmax is not None and exmax.t == D_TRUE
            if b"minimum" in kw:
                lo = max(lo, self.bound(kw[b"minimum"], "minimum", F, True, bmin))
            if b"maximum" in kw:
                hi = min(hi, self.bound(kw[b"maximum"], "maximum", F, False, bmax))
            if exmin is not None and exmin.t == D_NUM:
                lo = max(lo, self.bound(exmin, "exclusiveMinimum", F, True, True))
            if exmax is not None and exmax.t == D_NUM:
                hi = min(hi, self.bound(exmax, "exclusiveMaximum", F, False, True))
            if lo > hi:
                self.err("no number satisfies the bounds")
            n = mk(K_NUM, isint=isint, cap=cap, F=F, lo=lo, hi=hi)
            n.cls = C_NUM
            return n
        if t == b"boolean":
            n = mk(K_LIT, lits=[b"false", b"true"])
        else:
            n = mk(K_LIT, lits=[b"null"])
        n.cls = lit_cls(n.lits)
        return n

    def count_pattern(self):
        self.npat += 1
        if self.npat > MAX_PATTERNS:
            self.err("too many patterns (at most %d)" % MAX_PATTERNS)

    def check_required(self, v, names):
        if v.t != D_ARR or any(k.t != D_STR for k in v.kids):
            self.err('"required" must be an array of strings')
        mask = 0
        for k in v.kids:
            r = self.raw(k)
            if r not in names:
                self.err('required property %s is not in "properties"' % r.decode("latin1"))
            mask |= 1 << names.index(r)
        return mask

    def bound(self, d, name, F, low, excl):
        """the bound as an integer count of 10^-F, rounded inward (exact for
        the numbers the matcher writes)"""
        if d.t != D_NUM:
            self.err('"%s" must be a number' % name)
        r = self.raw(d)
        neg = r[0] == 0x2D
        if neg:
            r = r[1:]
        mant, exp = r, 0
        for ch in (b"e", b"E"):
            if ch in mant:
                mant, e = mant.split(ch)
                if len(e.lstrip(b"+-")) > 3:
                    self.err('"%s" is out of range' % name)
                exp = int(e)
        if b"." in mant:
            ip, fp = mant.split(b".")
        else:
            ip, fp = mant, b""
        digits = (ip + fp).lstrip(b"0")
        if len(digits) > 18:
            self.err('"%s" has too many digits' % name)
        D = int(digits) if digits else 0
        t = exp - len(fp) + F
        BEY = MAXMAG + 1
        if D == 0:
            q, rem = 0, 0
        elif t >= 0:
            if t > 18 or D > MAXMAG // (10 ** t):
                q, rem = BEY, 0
            else:
                q, rem = D * 10 ** t, 0
        elif -t > 18:
            q, rem = 0, D
        else:
            q, rem = divmod(D, 10 ** (-t))
        up = 1 if rem else 0
        if low:
            if not excl:      # ceil(x)
                v = -q if neg else q + up
            else:             # floor(x) + 1
                v = (-(q + up) + 1) if neg else q + 1
        else:
            if not excl:      # floor(x)
                v = -(q + up) if neg else q
            else:             # ceil(x) - 1
                v = (-q - 1) if neg else q + up - 1
        return max(-BEY, min(BEY, v))

    def ref(self, d):
        if d.t != D_STR:
            self.err('"$ref" must be a string')
        r = self.raw(d)[1:-1]
        if r == b"#":
            name = None
        elif r.startswith(b"#/$defs/") and len(r) > 8 and b"/" not in r[8:]:
            name = (b"$defs", r[8:])
        elif r.startswith(b"#/definitions/") and len(r) > 14 and b"/" not in r[14:]:
            name = (b"definitions", r[14:])
        else:
            self.err('"$ref" must be "#", "#/$defs/NAME" or "#/definitions/NAME"')
        if name not in self.defs:
            self.err('unknown "$ref": %s' % r.decode("latin1"))
        ent = self.defs[name]
        if ent[1] is None:
            node = mk(K_REF, target=None)
            ent[1] = node
            saved = self.path
            self.path = [] if name is None else [name[0], name[1]]
            node.target = self.compile(ent[0])
            self.path = saved
        return ent[1]


def node_cls(n, depth=0):
    if n.kind == K_REF:
        if n.target is None or depth > 64:
            return C_ALL
        return node_cls(n.target, depth + 1)
    return n.cls


def resolve(n):
    k = 0
    while n.kind == K_REF:
        n = n.target
        k += 1
        if n is None or k > 64:
            raise SchemaError('schema: "$ref" cycle')
    return n


def compile_schema(kind, src):
    """kind 1: any JSON object; kind 2: JSON Schema text -> root node"""
    if kind == 1:
        return Compiler(b"").gobj()
    if len(src) > MAX_SCHEMA:
        raise SchemaError("schema too large (at most %d bytes)" % MAX_SCHEMA)
    d = parse_json(src)
    c = Compiler(src)
    c.defs[None] = [d, None]
    if d.t == D_OBJ:
        for k, v in zip(d.keys, d.kids):
            kn = c.raw(k)[1:-1]
            if kn in (b"$defs", b"definitions"):
                if v.t != D_OBJ:
                    c.err('"%s" must be an object' % kn.decode())
                for dk, dv in zip(v.keys, v.kids):
                    key = (kn, c.raw(dk)[1:-1])
                    if key not in c.defs and len(c.defs) >= MAX_DEFS:
                        c.err("too many definitions (at most %d)" % (MAX_DEFS - 1))
                    c.defs[key] = [dv, None]
    root = c.compile(d)
    for name, ent in c.defs.items():
        if ent[1] is not None:
            resolve(ent[1])
    for n in c.deferred:
        seen = 0
        for b in n.br:
            k = node_cls(b)
            if k & seen:
                raise SchemaError("schema: anyOf branches must start with different JSON types")
            seen |= k
        n.cls = seen
    return root


# ============================================================================
# Matcher
# ============================================================================
OK, REJECT, POP_DONE, POP_REDO, PUSH_REDO = 0, 1, 2, 3, 4


class Frame:
    __slots__ = ("node", "st", "ws", "a", "b", "c", "d")

    def __init__(self, node):
        self.node, self.st, self.ws, self.a, self.b, self.c, self.d = node, 0, 0, 0, 0, 0, 0

    def copy(self):
        f = Frame(self.node)
        f.st, f.ws, f.a, f.b, f.c, f.d = self.st, self.ws, self.a, self.b, self.c, self.d
        return f


def allowed_keys(n, a):
    """the property indices that may come next (from index a)"""
    cnt = len(n.props)
    if a >= cnt:
        return 0
    req = n.req >> a
    j = a + (req & -req).bit_length() - 1 if req else cnt - 1
    return ((1 << (j + 1)) - 1) & ~((1 << a) - 1)


def can_close(n, a):
    return n.anykeys or (n.req >> a) == 0


def num_feasible(n, f):
    """can the number written so far still end inside the bounds?"""
    neg = f.a & 1
    S = 10 ** n.F
    ni = (f.a >> 8) & 0xFF
    nf = (f.a >> 16) & 0xFF
    I = f.c
    ivals = []
    if f.st == 1:
        ivals.append((0, 10 ** n.cap * S - 1))
    elif f.st == 2:
        if f.a & 4:
            ivals.append((0, S - 1))
        else:
            for k in range(0, n.cap - ni + 1):
                p = 10 ** k
                ivals.append((I * p * S, (I + 1) * p * S - 1))
    elif f.st == 3:
        ivals.append((I * S, I * S + S - 1))
    else:
        u = 10 ** (n.F - nf)
        M = I * S + f.d * u
        ivals.append((M, M + u - 1))
    for (ml, mh) in ivals:
        lo, hi = (-mh, -ml) if neg else (ml, mh)
        if lo <= n.hi and hi >= n.lo:
            return True
    return False


def num_can_end(n, f):
    if f.st not in (2, 4):
        return False
    S = 10 ** n.F
    nf = (f.a >> 16) & 0xFF
    M = f.c * S + (f.d * 10 ** (n.F - nf) if f.st == 4 else 0)
    v = -M if f.a & 1 else M
    return n.lo <= v <= n.hi


def utf8_lead(b):
    """-> (continuation bytes, lowest, highest next byte) or None"""
    if 0xC2 <= b <= 0xDF:
        return 1, 0x80, 0xBF
    if b == 0xE0:
        return 2, 0xA0, 0xBF
    if 0xE1 <= b <= 0xEC or 0xEE <= b <= 0xEF:
        return 2, 0x80, 0xBF
    if b == 0xED:
        return 2, 0x80, 0x9F
    if b == 0xF0:
        return 3, 0x90, 0xBF
    if 0xF1 <= b <= 0xF3:
        return 3, 0x80, 0xBF
    if b == 0xF4:
        return 3, 0x80, 0x8F
    return None


class Matcher:
    def __init__(self, root):
        self.root = resolve(root)
        self.reset()

    def reset(self):
        self.stack = [Frame(self.root)]
        self.done = False
        self.dead = False

    def snapshot(self):
        return ([f.copy() for f in self.stack], self.done)

    def restore(self, s):
        self.stack = [f.copy() for f in s[0]]
        self.done = s[1]

    def push(self, node):
        if len(self.stack) >= MAX_DEPTH:
            return False
        self.stack.append(Frame(resolve(node)))
        return True

    def child_done(self):
        if not self.stack:
            self.done = True
            return
        p = self.stack[-1]
        if p.node.kind == K_OBJ:
            if p.st == 4:
                p.st = 5
                p.a = p.b + 1
            else:            # 7: the key of a generic object
                p.st = 3
        else:
            p.st = 3
            p.a += 1

    def feed(self, b):
        if self.done:
            return False
        while True:
            f = self.stack[-1]
            n = f.node
            if f.st == 0:
                if b in WS:
                    return self.gap_ws(f, b) == OK
                if n.kind == K_ANYOF:
                    c = byte_class(b)
                    for br in n.br:
                        if node_cls(br) & c:
                            f.node = resolve(br)
                            break
                    else:
                        return False
                    continue
            r = self.step(f, n, b)
            if r == OK:
                return True
            if r == REJECT:
                return False
            if r == PUSH_REDO:
                continue          # the child just pushed takes the byte
            self.stack.pop()
            self.child_done()
            if r == POP_DONE:
                return True
            if not self.stack:
                return False      # a byte after the root value
            # POP_REDO: the parent takes the byte

    @staticmethod
    def gap_ws(f, b):
        """whitespace in a gap: nothing, one space, or a newline and up to
        WS_INDENT spaces / tabs (ws: 0 none, 0xFF a space, 1 + indent after
        a newline)"""
        if b == 0x0A:
            if f.ws:
                return REJECT
            f.ws = 1
            return OK
        if b == 0x20 and f.ws == 0:
            f.ws = 0xFF
            return OK
        if b == 0x0D or not (1 <= f.ws <= WS_INDENT):
            return REJECT
        f.ws += 1
        return OK

    def step(self, f, n, b):
        k = n.kind
        if k == K_OBJ:
            st = f.st
            if st == 0:
                if b != 0x7B:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            if st in (1, 6):
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x7D and st == 1 and can_close(n, f.a):
                    return POP_DONE
                if b != 0x22:
                    return REJECT
                f.ws = 0
                if n.anykeys:
                    f.st = 7
                    if not self.push(n.keynode):
                        return REJECT
                    return PUSH_REDO     # the quote opens the key's string
                m = allowed_keys(n, f.a)
                if not m:
                    return REJECT
                f.c, f.d, f.st = m, 1, 2
                return OK
            if st == 2:
                m, out, full, i = f.c, 0, -1, 0
                while m:
                    if m & 1:
                        key = n.props[i][0]
                        if f.d < len(key) and key[f.d] == b:
                            out |= 1 << i
                            if f.d + 1 == len(key):
                                full = i
                    m >>= 1
                    i += 1
                if not out:
                    return REJECT
                f.d += 1
                if full >= 0:
                    f.b, f.st = full, 3
                else:
                    f.c = out
                return OK
            if st == 3:
                if b in WS:
                    return self.gap_ws(f, b)
                if b != 0x3A:
                    return REJECT
                f.ws, f.st = 0, 4
                child = n.valnode if n.anykeys else n.props[f.b][1]
                return OK if self.push(child) else REJECT
            if st == 5:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x2C:
                    if n.anykeys or allowed_keys(n, f.a):
                        f.ws, f.st = 0, 6
                        return OK
                    return REJECT
                if b == 0x7D and can_close(n, f.a):
                    return POP_DONE
                return REJECT
            return REJECT
        if k == K_ARR:
            st = f.st
            if st == 0:
                if b != 0x5B:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            if st == 1:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x5D:
                    return POP_DONE if n.mn == 0 else REJECT
                if n.mx == 0:
                    return REJECT
                f.st, f.ws = 2, 0
                return PUSH_REDO if self.push(n.item) else REJECT
            if st == 3:
                if b in WS:
                    return self.gap_ws(f, b)
                if b == 0x2C:
                    if f.a >= n.mx:
                        return REJECT
                    f.st, f.ws = 2, 0
                    return OK if self.push(n.item) else REJECT
                if b == 0x5D and f.a >= n.mn:
                    return POP_DONE
                return REJECT
            return REJECT
        if k == K_STR:
            if f.st == 0:
                if b != 0x22:
                    return REJECT
                f.st, f.ws = 1, 0
                return OK
            rem = (f.b >> 4) & 3
            if rem:
                if not ((f.b >> 8) & 0xFF <= b <= (f.b >> 16) & 0xFF):
                    return REJECT
                f.b = ((rem - 1) << 4) | (0x80 << 8) | (0xBF << 16)
                return OK
            esc = f.b & 7
            if esc == 1:
                if b == 0x75:
                    f.b = 2
                    return OK
                if b in b'"\\/bfnrt':
                    f.b = 0
                    return OK
                return REJECT
            if esc >= 2:
                if not is_hex(b):
                    return REJECT
                f.b = 0 if esc == 5 else esc + 1
                return OK
            if b == 0x22:
                if f.a < n.minlen:
                    return REJECT
                if n.rx is not None and not rx_accepts(n.rx, f.c):
                    return REJECT
                return POP_DONE
            if b < 0x20:
                return REJECT
            if f.a >= n.maxlen:          # a character starts
                return REJECT
            if b == 0x5C:
                if n.rx is not None:
                    return REJECT
                f.a += 1
                f.b = 1
                return OK
            if b >= 0x80:
                u = utf8_lead(b)
                if u is None:
                    return REJECT
                if n.rx is not None:
                    s = rx_step(n.rx, f.c, 0x80)
                    if not s:
                        return REJECT
                    f.c = s
                f.a += 1
                f.b = (u[0] << 4) | (u[1] << 8) | (u[2] << 16)
                return OK
            if n.rx is not None:
                s = rx_step(n.rx, f.c, b)
                if not s:
                    return REJECT
                f.c = s
            f.a += 1
            return OK
        if k == K_NUM:
            st = f.st
            isdig = 0x30 <= b <= 0x39
            if st == 0:
                if b == 0x2D:
                    if n.lo >= 0:
                        return REJECT
                    f.a, f.st, f.ws = 1, 1, 0
                    return OK if num_feasible(n, f) else REJECT
                if not isdig:
                    return REJECT
                f.ws = 0
                st = f.st = 1
            if st in (1, 2):
                if isdig:
                    ni = (f.a >> 8) & 0xFF
                    if ni >= 1 and f.a & 4:
                        return REJECT
                    if ni >= n.cap:
                        return REJECT
                    if ni == 0 and b == 0x30:
                        f.a |= 4
                    f.c = f.c * 10 + (b - 0x30)
                    f.a += 1 << 8
                    f.st = 2
                    return OK if num_feasible(n, f) else REJECT
                if st == 2 and b == 0x2E and n.F > 0:
                    f.st = 3
                    f.a |= 2
                    return OK if num_feasible(n, f) else REJECT
                if st == 2 and num_can_end(n, f):
                    return POP_REDO
                return REJECT
            if isdig:                     # 3, 4: decimals
                nf = (f.a >> 16) & 0xFF
                if nf >= n.F:
                    return REJECT
                f.d = f.d * 10 + (b - 0x30)
                f.a += 1 << 16
                f.st = 4
                return OK if num_feasible(n, f) else REJECT
            if st == 4 and num_can_end(n, f):
                return POP_REDO
            return REJECT
        if k == K_LIT:
            lits = n.lits
            if f.st == 0:
                f.st, f.ws, f.a, f.b, f.c = 1, 0, 0, len(lits), 0
            lo, hi, p = f.a, f.b, f.c
            i = lo
            while i < hi and len(lits[i]) <= p:
                i += 1
            while i < hi and lits[i][p] < b:
                i += 1
            j = i
            while j < hi and lits[j][p] == b:
                j += 1
            if i == j:
                return POP_REDO if len(lits[lo]) == p else REJECT
            f.a, f.b, f.c = i, j, p + 1
            if j - i == 1 and len(lits[i]) == p + 1:
                return POP_DONE
            return OK
        return REJECT

    def can_finish(self):
        if self.done:
            return True
        if len(self.stack) != 1:
            return False
        f = self.stack[0]
        n = f.node
        if n.kind == K_NUM:
            return num_can_end(n, f)
        if n.kind == K_LIT:
            return f.st == 1 and len(n.lits[f.a]) == f.c
        return False

    def feed_bytes(self, bs):
        """feed until a byte is refused; the state stays before that byte"""
        for i, b in enumerate(bs):
            s = self.snapshot()
            if not self.feed(b):
                self.restore(s)
                return i
        return len(bs)


# ============================================================================
# Vocabulary and masks
# ============================================================================
class Vocab:
    def __init__(self, toks, sample_n, eos1, eos2, extra=()):
        self.toks = toks
        self.sample_n = sample_n
        self.eos = (eos1, eos2)
        m = min(eos1, eos2)
        lim = m if m >= len(toks) // 2 else len(toks)
        ex = set(extra) | {eos1, eos2}
        self.elig = []
        for i, t in enumerate(toks):
            if i >= sample_n or i >= lim or i in ex:
                continue
            if not (1 <= len(t) <= MAX_TOKLEN):
                continue
            if len(t) >= 4 and t[:2] == b"<|" and t[-2:] == b"|>":
                continue
            self.elig.append(i)
        self.elig_set = set(self.elig)


def mask_brute(m, voc):
    """the ids allowed next, and whether the end of text may come"""
    out = set()
    if not m.dead:
        s = m.snapshot()
        for i in voc.elig:
            ok = True
            for b in voc.toks[i]:
                if not m.feed(b):
                    ok = False
                    break
            m.restore(s)
            if ok:
                out.add(i)
    fin = (not m.dead) and m.can_finish()
    if fin or not out:
        for e in voc.eos:
            if e < voc.sample_n:
                out.add(e)
    return out, fin


def check_token(m, voc, tid):
    if m.dead:
        return False
    if tid in voc.eos:
        return m.can_finish()
    if tid not in voc.elig_set:
        return False
    s = m.snapshot()
    ok = m.feed_bytes(voc.toks[tid]) == len(voc.toks[tid])
    m.restore(s)
    return ok


def accept_token(m, voc, tid):
    if tid in voc.eos:
        return True
    if m.dead or not voc.toks[tid]:
        m.dead = True
        return False
    for b in voc.toks[tid]:
        if not m.feed(b):
            m.dead = True
            return False
    return True


if __name__ == "__main__":
    try:
        root = compile_schema(2, sys.argv[1].encode())
    except SchemaError as e:
        print("ERR", e)
        sys.exit(1)
    m = Matcher(root)
    data = sys.argv[2].encode() if len(sys.argv) > 2 else b""
    k = m.feed_bytes(data)
    print("accepted %d/%d done=%s finish=%s" % (k, len(data), m.done, m.can_finish()))
