"""Reads a home's layout out of an agent's words: which rooms there are, on which floor, and which open into which. Rooms are the points of a graph, doors and stairs its links.

Used only to test how well a layout can be told from outside (layout_test.py). The pages stay in the working folder; only counts and rates leave it.
"""
import re

ROOMS = [("kitchen diner", r"(?:living|lounge|sitting|family|breakfast|dining)(?: room| area)?\s*(?:/|-)\s*(?:dining(?: room)?\s*/\s*)?kitchen|kitchen\s*(?:/|-| )\s*(?:open plan )?(?:dining|diner|breakfast|family|living|sitting|day)(?:\s*(?:room|area|kitchen))?|(?:dining|breakfast|living|family) kitchen|open[- ]plan[^|.,;]{0,40}kitchen|kitchen[^|.,;]{0,25}open[- ]plan"),
         ("kitchen", r"kitchen(?:ette)?"), ("dining room", r"(?:separate |formal )?dining room"),
         ("living room", r"(?:through[ -])?lounge(?:\s*/\s*din(?:er|ing room))?|living room|sitting room|drawing room|family room|front room|reception room(?: (?:one|two|three|1|2|3))?|snug|morning room|living area"),
         ("study", r"study|home office|\boffice\b"), ("conservatory", r"conservatory|sun ?room|garden room|orangery"), ("utility", r"utility(?: room)?|laundry(?: room)?|boot room"),
         ("wc", r"cloak ?room|\bw\.?c\.?\b(?! with)|guest wc|separate (?:wc|toilet)|downstairs (?:wc|toilet|cloakroom)"), ("ensuite", r"en[- ]?suites?"), ("bathroom", r"(?:family |main |house )?bath(?:room)?\b(?:/w\.?c\.?)?|shower room|wet room"),
         ("bedroom", r"bedrooms?(?:\s*(?:one|two|three|four|five|six|\d))?|master bedroom|principal bedroom"), ("landing", r"landing"), ("hall", r"(?:entrance |reception |inner |spacious |welcoming )*hall(?:way)?\b|entrance lobby|vestibule|entrance porch|\bporch\b")]
RX = re.compile("|".join(f"(?P<r{i}>{p})" for i, (_, p) in enumerate(ROOMS)), re.I); NAME = [n for n, _ in ROOMS]
STOP = re.compile(r"(?i)similar properties|other properties|properties you may|recently (?:viewed|added)|related properties|you may also|recommended|please wait,? map|view other properties|viewing arrangements|mortgage calculator|agents? notes?|disclaimer|cookies")
DOOR = re.compile(r"(?i)\b(?:doors?|opening|arch(?:way)?|access|stairs?(?:case)?)\b[^|.;]{0,30}?\b(?:to|into|leads?|leading|giving|through)\b|leads? (?:to|into|through)|leading (?:to|into|through|off)|opens? (?:in)?to|open plan to|open to|off (?:which|the)|giving access to")
FLOOR = [(3, r"second floor|third floor|top floor|attic|loft (?:room|bedroom)"), (2, r"first floor|upstairs|upper floor"), (1, r"ground floor|downstairs|lower ground")]
UP = re.compile(r"(?i)stairs?(?:case)?\b[^|.;]{0,40}?(?:first floor|landing|ris|up|lead)")
WORDN = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8)
OUTSIDE = re.compile(r"(?i)communal (?:entrance )?hall|village hall|town hall|walking distance|nearby|local (?:shops|amenities|schools)")


def cut(text, title_from="§"):
    """The part of the page about this home: from its heading to the first sign of other homes or the small print."""
    i = text.rfind(title_from) if title_from in text[:int(len(text) * .6)] else 0; i = text.find(title_from) if i < 0 else i; t = text[max(i, 0):]; m = STOP.search(t, 300); return OUTSIDE.sub(" ", t[:m.start()] if m else t)


def rooms(t): return [(m.start(), m.end(), NAME[int(m.lastgroup[1:])], m[0]) for m in RX.finditer(t)]


def graph(t):
    """Rooms and links. A piece of text belongs to the last room that began a line; 'door to the kitchen' inside it links the two."""
    L = []; here = None; floor = 1; seen = {}
    for seg in re.split(r"\s*[|•*]\s*|\s+[–-]\s+", t):
        for f, p in FLOOR:
            if re.match(rf"(?i)\W*(?:the |to the )?(?:{p})", seg): floor = f
        R = rooms(seg)
        if R and R[0][0] < 4: here = R[0][2] if R[0][2] != "bedroom" else re.sub(r"(?i)master|principal", "one", R[0][3]).lower().strip(); seen.setdefault(here, floor)
        for s in re.split(r"(?<=[.;])\s", seg):
            R = rooms(s)
            for d in DOOR.finditer(s):
                src = next((r[2] for r in reversed(R) if r[1] <= d.start() + 1), None) or here; to = [r for r in R if r[0] >= d.end() - 1 and not re.search(r"[.;]", s[d.end():r[0]])][:6]
                if src is None: src = "hall" if re.search(r"(?i)front door|entrance door|entered", s[:d.start() + 8]) and False else None
                for r in to:
                    if src and r[2] != src: L.append((src.split(" ")[0] if src.startswith("bedroom") else src, r[2], "stairs" if re.search("(?i)stair", d[0]) else "door"))
            if UP.search(s): L.append((here or "hall", "landing", "stairs"))
    return seen, sorted(set(L))


def facts(text, title=""):
    """What a person would say about the layout: 1 yes, 0 no, None where the page does not describe the rooms."""
    t = cut(text); R = rooms(t); kinds = {r[2] for r in R}
    if not ({"kitchen", "kitchen diner"} & kinds and ({"living room", "dining room"} & kinds or "kitchen diner" in kinds) and len(R) >= 6): return None
    b = [WORDN.get(x.lower(), None) or int(x) if x.isdigit() or x.lower() in WORDN else None for x in re.findall(r"(?i)\b(\d{1,2}|one|two|three|four|five|six|seven|eight)[ -](?:good[ -]sized? |double |generous |spacious |further )*bed(?:room)?s?\b", t)]; b = [x for x in b if x and x < 10]
    low = re.search(r"(?i)(?:ground floor|downstairs|lower) (?:family )?(?:bathroom|shower room)|bathroom[^|.]{0,20}(?:ground floor|downstairs)", t); g = re.search(r"(?i)(?:ground floor|downstairs) (?:double )?bedroom|bedroom[^|.]{0,25}(?:ground floor|downstairs)", t)
    n_living = len({re.sub(r"\W+", " ", r[3].lower()).strip() for r in R if r[2] in ("living room", "dining room", "study")} - {"living area"}); two = re.search(r"(?i)\b(?:two|three|four|2|3|4)[ -](?:separate |good |spacious )*reception", t); S, L = graph(t)
    return dict(beds=max(b) if b else None, open_kitchen=int("kitchen diner" in kinds), dining_room=int("dining room" in kinds), hall=int("hall" in kinds), wc=int("wc" in kinds), ensuite=int("ensuite" in kinds), utility=int("utility" in kinds), conservatory=int("conservatory" in kinds), study=int("study" in kinds), two_living=int(bool(two) or n_living >= 2),
                bath_down=int(bool(low)), bed_down=int(bool(g)), third_floor=int(bool(re.search(FLOOR[0][1].replace("top floor|", ""), t, re.I))), room_words=len(R), links=L)
