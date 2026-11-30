"""Order common and unique strips into one diff-style walk through both videos."""

from dataclasses import dataclass, replace

from .match import Result, Strip

COMMON = "common"
ONLY_A = "only_a"
ONLY_B = "only_b"


@dataclass(frozen=True)
class Item:
    kind: str
    length: int          # frames
    a_start: int         # first frame of A, or the frame A is paused on
    b_start: int         # first frame of B, or the frame B is paused on
    note: str = ""       # "", "MOVED" or "REPEAT" for common items


def backbone(strips, slack):
    """The heaviest chain of strips that appear in the same order in A and B."""
    ordered = sorted(strips, key=lambda s: (s.a_start, s.b_start))
    best = [s.length for s in ordered]
    previous = [None] * len(ordered)
    for i, strip in enumerate(ordered):
        for j in range(i):
            other = ordered[j]
            if (strip.a_start >= other.a_end - slack
                    and strip.b_start >= other.b_end - slack
                    and best[j] + strip.length > best[i]):
                best[i] = best[j] + strip.length
                previous[i] = j
    if not ordered:
        return []
    index = max(range(len(ordered)), key=best.__getitem__)
    chain = []
    while index is not None:
        chain.append(ordered[index])
        index = previous[index]
    return chain[::-1]


def _overlap(start, end, ranges):
    return sum(max(0, min(end, e) - max(start, s)) for s, e in ranges)


def _note(strip: Strip, chain):
    a_used = _overlap(strip.a_start, strip.a_end, [(s.a_start, s.a_end) for s in chain])
    b_used = _overlap(strip.b_start, strip.b_end, [(s.b_start, s.b_end) for s in chain])
    return "REPEAT" if max(a_used, b_used) > strip.length / 2 else "MOVED"


def build_timeline(result: Result, n_a: int, n_b: int, sliver: int, slack: int = 2):
    """Walk A in order, slotting content only in B in where it sits in B.

    Moved and repeated strips are shown at their position in A. At the same
    point, content only in A comes before content only in B.
    """
    chain = backbone(result.strips, slack)
    in_chain = set(chain)

    entries = []  # (position in A, tie break, position in B, item kind, data)
    for strip in result.strips:
        entries.append((strip.a_start, 2, strip.b_start, COMMON, strip))
    for span in result.only_a:
        entries.append((span.start, 0, 0, ONLY_A, span))
    for span in result.only_b:
        following = next((s for s in chain if s.b_start >= span.end - slack), None)
        anchor = following.a_start if following else n_a
        entries.append((anchor, 1, span.start, ONLY_B, span))

    items = []
    a_cursor = b_cursor = 0  # where each side would pause
    for _, _, _, kind, data in sorted(entries, key=lambda e: e[:3]):
        if kind == COMMON:
            note = "" if data in in_chain else _note(data, chain)
            items.append(Item(COMMON, data.length, data.a_start, data.b_start, note))
            if data in in_chain:
                a_cursor, b_cursor = data.a_end, data.b_end
        elif kind == ONLY_A:
            paused = min(max(b_cursor - 1, 0), n_b - 1)
            items.append(Item(ONLY_A, data.end - data.start, data.start, paused,
                              "BLANK" if data.blank else ""))
            a_cursor = data.end
        else:
            paused = min(max(a_cursor - 1, 0), n_a - 1)
            items.append(Item(ONLY_B, data.end - data.start, paused, data.start,
                              "BLANK" if data.blank else ""))
            b_cursor = data.end
    return _close_slivers(items, n_a, n_b, sliver)


def _plays(item, side):
    return item.kind in (COMMON, ONLY_A if side == "a" else ONLY_B)


def _close_slivers(items, n_a, n_b, sliver):
    """Stretch items over leftovers too short to report, so playback never skips."""
    for side, total in (("a", n_a), ("b", n_b)):
        playing = sorted((i for i, item in enumerate(items) if _plays(item, side)),
                         key=lambda i: getattr(items[i], f"{side}_start"))
        starts = [getattr(items[i], f"{side}_start") for i in playing] + [total]
        reached = 0
        for position, index in enumerate(playing):
            item = items[index]
            reached = max(reached, getattr(item, f"{side}_start") + item.length)
            gap = starts[position + 1] - reached
            if 0 < gap < sliver:
                items[index] = replace(item, length=item.length + gap)
                reached += gap
    return items


def select_items(items, mode: str, context: int):
    """Filter the walk for a render: "diff", "common" or "unique".

    In "unique" mode each run of unique items is preceded by up to `context`
    frames of the shared strip before it, so you can see where you are.
    """
    if mode == "diff":
        return list(items)
    if mode == "common":
        return [i for i in items if i.kind == COMMON]
    out = []
    previous = None
    for item in items:
        if item.kind != COMMON and item.note != "BLANK":
            if previous is not None and previous.kind == COMMON and context > 0:
                tail = min(context, previous.length)
                skip = previous.length - tail
                out.append(Item(COMMON, tail, previous.a_start + skip,
                                previous.b_start + skip, "CONTEXT"))
            out.append(item)
        previous = item
    return out
