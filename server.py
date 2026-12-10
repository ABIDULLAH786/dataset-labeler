#!/usr/bin/env python3
"""
Dataset Labeler - a local web tool for drawing boxes on folders of images.

Pointing at an 8 px drone in words does not work. This serves image folders in a browser so the
box can be drawn where the target actually is, and writes the YOLO label straight back to disk
beside the image.

Four things here exist because of what these frames are:

  contrast on demand   CLAHE, served as a query parameter. Many hard frames have the drone in
                       shade against a building where the region averages 52/255 and nothing is
                       visible raw. The enhancement is for LOOKING ONLY - the stored image on
                       disk is never modified.
  snap                 a click is turned into a box that hugs whatever is actually there, so
                       labels do not end up with a lot of empty space around the target.
  assisted candidates  a detection model plus frame differencing plus a local z-score, offered
                       as suggestions to accept or ignore. The model is never trusted on its
                       own - it is usually the model being retrained.

CLASSES are per dataset, not per tool. The class list is read from whatever the folder already
carries - data.yaml, classes.txt or notes.json - so an existing dataset opens with its own names
rather than something imposed on it, and is written back to classes.txt. Any class may be
renamed, added or reordered; reordering is reported back as a warning, because class indices are
positional and every label already on disk refers to them by number.

LAYOUTS. Both of the shapes these folders come in are read and written in place:

    images/ + labels/   <folder>/images/*.jpg  with  <folder>/labels/*.txt
    flat                <folder>/*.jpg         with  <folder>/*.txt beside them

Optional annotated/, crops/ and REVIEW.csv are kept in step when they already exist, and are
never created.

STATE. A frame is in exactly one of these, which is what the gallery tabs filter on:

    unassigned   no label file at all - nobody has looked at this frame yet
    annotated    a label file with at least one box
    null         a label file that is empty - verified as having nothing in it
    rejected     listed in .labeller/rejected.txt - unusable frame, excluded from export
    deleted      listed in .labeller/deleted.json with the time it was deleted. A soft delete:
                 the image and its label stay where they are, so restoring puts the frame back
                 exactly as it was. Only "delete forever" from the Deleted tab removes files.

Usage:
  ./server.py                                  browse from your home directory
  ./server.py --root /path/to/folders          open with that folder selected
  ./server.py --base /mnt/data --port 8001     browse anywhere under /mnt/data
  ./server.py --root ... --model weights.pt    enable assisted candidates
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
app = FastAPI(title="Dataset Labeler")


# The page and its script must always be revalidated. Without a Cache-Control header the
# browser cached app.js heuristically for hours, so after an update it ran the old script
# under the new index.html. no-cache still lets the ETag answer 304, so reloads stay cheap.
@app.middleware("http")
async def revalidate_ui(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response

BASE: Path = Path.home()          # the sandbox the browser may not climb out of
ROOT: Path | None = None          # the folder currently being worked in
MODEL_PATH: str | None = None
MODEL_INFO: dict = {"name": None, "source": "none"}   # your own model, if any (for the header)
NO_MODELS = False                                     # --no-model: imaging only
MODEL_DIR = HERE / "model"
# The COCO fallback. Not shipped with the code: Ultralytics downloads these weights once on first
# use. They are kept OUTSIDE model/, so a downloaded COCO file is never mistaken for your model.
COCO_WEIGHTS = os.environ.get("LABELLER_COCO", "yolo11m.pt")
COCO_CACHE = Path.home() / ".cache" / "drone-labeler" / "weights"
LOCK_BASE = False            # refuse to follow a chosen folder out of --base
_clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))

IMG_EXT = (".jpg", ".jpeg", ".png")
FIELDS = ["image", "labelled", "score", "box_w_px", "found_by", "note"]
SIDE = ".labeller"                # per-folder state the tool owns; never training data
THUMB_CACHE = Path.home() / ".cache" / "dataset-labeler" / "thumbs"

# No default class. A made-up "object" gets saved into real label files by whoever does not
# notice it, and a class list is the one thing the tool must not invent on someone's behalf.
# What it does instead is REMEMBER: the last list used is kept here and offered to the next
# folder that names none of its own, so a list is created once and carries across folders.
REMEMBERED = Path.home() / ".config" / "dataset-labeler" / "classes.txt"
PALETTE = ["#f5c518", "#2fb673", "#3c90e0", "#9b5fd0", "#e0614f", "#17a8a0", "#e0699f",
           "#6b7fa8", "#c08a3e", "#7cb342"]


# ---------------------------------------------------------------- paths

def inside(p: Path, parent: Path) -> bool:
    p, parent = p.resolve(), parent.resolve()
    return p == parent or parent in p.parents


def active_root() -> Path:
    if ROOT is None:
        raise HTTPException(400, "no folder selected yet")
    return ROOT


def folder_dir(folder: str) -> Path:
    """Resolve a folder id (its path relative to the active root) to a real directory."""
    root = active_root()
    d = (root / folder).resolve() if folder not in ("", ".") else root.resolve()
    if not inside(d, root):
        raise HTTPException(400, "folder outside the selected root")
    if not d.is_dir():
        raise HTTPException(404, f"no such folder: {folder}")
    return d


def image_dir(d: Path) -> Path:
    """Where this folder's images live: images/ when it has one, else the folder itself."""
    return d / "images" if (d / "images").is_dir() else d


def label_dir(d: Path, make: bool = False) -> Path:
    """
    Where this folder's labels live.

    The images/ + labels/ layout keeps them in a sibling directory. A flat folder keeps the
    .txt beside the .jpg, which is the other convention YOLO tools use and the one that does
    not surprise anyone looking in the folder afterwards.
    """
    if (d / "images").is_dir():
        ld = d / "labels"
        if make:
            ld.mkdir(exist_ok=True)
        return ld
    twin = split_twin(d)
    if twin is not None:
        if make:
            twin.mkdir(parents=True, exist_ok=True)
        return twin
    return d


def split_twin(d: Path):
    """
    The labels folder for an image folder that sits INSIDE images/ - the per-category layout

        train/images/bird/*.jpg   with   train/labels/bird/*.txt

    found by swapping the last "images" in the path for "labels", which is the rule Ultralytics
    itself uses. Only when that labels/ folder exists beside images/; otherwise None, and the
    folder is treated as flat.
    """
    parts = d.parts
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] == "images":
            base = Path(*parts[:i])
            if (base / "labels").is_dir():
                return base / "labels" / Path(*parts[i + 1:]) if i + 1 < len(parts) else base / "labels"
            return None
    return None


def name_key(name: str):
    """
    Order by file name, as a file manager does: case-insensitive, and runs of digits compared as
    numbers, so "clip_9" comes before "clip_10" and each clip's frames stay together in order.

    Frames used to be sorted by their trailing number first. In a folder holding several clips
    that interleaved them - every clip's _00001, then every clip's _00002 - which looked like a
    shuffle, and it also gave AI assist's motion step a neighbour from a different clip.
    """
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower())
            for t in re.split(r"(\d+)", name) if t], name


def images_of(d: Path):
    """The folder's frames, always in name order: the one ordering the labeller uses."""
    return sorted((p for p in image_dir(d).iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXT),
                  key=lambda q: name_key(q.name))


# Scanning a folder means stat-ing every image and reading every label file. On 2,000 frames
# that is 200 ms, and it was being paid again on every page change, tab switch and save. The
# answer is cached against the modification times of the two directories that can invalidate
# it, so an edit is still seen immediately but an unchanged folder is free.
_SCAN: dict = {}
_WALK: dict = {}
WALK_TTL = 20.0                  # seconds a directory listing is reused for


def _stamp(d: Path) -> tuple:
    """
    A fingerprint that changes whenever anything the scan depends on changes.

    A directory's own mtime is not enough: writing into a label file that already exists does
    not touch the directory, so a cache keyed on that alone never notices an edit - it reports
    stale counts, which is worse than being slow. The newest mtime among the label files is
    the part that actually moves, and scandir gets it without opening anything.
    """
    out = []
    for sub in (image_dir(d), d / SIDE):
        try:
            out.append(sub.stat().st_mtime_ns)
        except OSError:
            out.append(0)
    newest = count = 0
    try:
        with os.scandir(label_dir(d)) as it:
            for e in it:
                if e.name.endswith(".txt"):
                    count += 1
                    m = e.stat().st_mtime_ns
                    if m > newest:
                        newest = m
    except OSError:
        pass
    return tuple(out) + (newest, count)


_IMSIZE: dict = {}


def folder_image_size(d: Path):
    """
    (W, H) for the folder, from its first frame. These folders hold one capture size, and
    reading a header per frame would cost more than the whole scan. (0, 0) if unreadable,
    which simply turns the size filter off rather than guessing.
    """
    key = str(d)
    if key in _IMSIZE:
        return _IMSIZE[key]
    wh = (0, 0)
    first = images_of(d)[:1]
    try:
        from PIL import Image                  # reads just the header
        for p in first:
            with Image.open(p) as im:
                wh = im.size
    except Exception:
        # Pillow is not in requirements.txt (Ultralytics brings it). Without this fallback every
        # box measured 0 px on a plain install, so "under 20 px" matched everything.
        for p in first:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                wh = (im.shape[1], im.shape[0])
    _IMSIZE[key] = wh
    return wh


def scan_frames(d: Path):
    """[(name, has_label, n_boxes, classes, status)] for a folder, cached on directory mtime."""
    key = str(d)
    stamp = _stamp(d)
    hit = _SCAN.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    rj = rejected_set(d)
    wh = folder_image_size(d)
    rows = []
    for p in images_of(d):
        has, n, cls, px = label_counts(d, p.stem, wh)
        rows.append((p.name, has, n, cls, status_of(has, n, p.name, rj), px))
    _SCAN[key] = (stamp, rows)
    return rows


def forget_scan(d: Path):
    _SCAN.pop(str(d), None)


def frame_no(name: str) -> int:
    """
    The trailing run of digits only.

    Joining every digit in the name gives 400001 for "fixed outdoor vid-4 dji mavic_00001" -
    the 4 from "vid-4" leaks in and the ordering silently changes.
    """
    m = re.findall(r"(\d+)", Path(name).stem)
    return int(m[-1]) if m else 0


def side_file(d: Path, name: str, make: bool = False) -> Path:
    s = d / SIDE
    if make:
        s.mkdir(exist_ok=True)
    return s / name


def rejected_set(d: Path) -> set:
    f = side_file(d, "rejected.txt")
    if not f.exists():
        return set()
    return {ln.strip() for ln in f.read_text().splitlines() if ln.strip()}


def write_rejected(d: Path, names: set):
    f = side_file(d, "rejected.txt", make=True)
    f.write_text("".join(sorted(n + "\n" for n in names)))


def deleted_map(d: Path) -> dict:
    """{frame name: unix time it was deleted}. Kept apart from the scan cache on purpose:
    the frame's own status (annotated, null...) is unchanged by deleting it, and is what a
    restore brings back."""
    f = side_file(d, "deleted.json")
    try:
        data = json.loads(f.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for k, v in data.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def write_deleted(d: Path, m: dict):
    f = side_file(d, "deleted.json", make=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(m, indent=0, sort_keys=True))
    os.replace(tmp, f)                 # never leave a half-written list behind


# ---------------------------------------------------------------- classes

def classes_file() -> Path:
    return active_root() / "classes.txt"


def classes_from_yaml(p: Path):
    """
    `names:` out of a dataset yaml, in either shape Ultralytics accepts.

    Written by hand rather than with a yaml parser so the tool has no import to satisfy for
    one field: names is either a mapping of index to name, or a plain list.
    """
    try:
        text = p.read_text()
    except OSError:
        return None
    # [^\S\n]* and not \s*: \s matches the newline, so a greedy \s* runs past "names:" and
    # captures the first line of the block beneath it as though it were written inline.
    m = re.search(r"^names:[^\S\n]*(.*)$", text, re.M)
    if not m:
        return None
    inline = m.group(1).strip()
    if inline.startswith("[") or inline.startswith("{"):
        body = inline[1:-1] if inline[-1:] in "]}" else inline[1:]
        out = []
        for part in body.split(","):
            part = part.strip()
            if not part:
                continue
            out.append(re.sub(r"^\d+\s*:\s*", "", part).strip("'\""))
        return out or None
    out = []
    for ln in text[m.end():].splitlines():
        if not ln.strip():
            continue
        if not ln.startswith((" ", "\t", "-")):
            break
        s = ln.strip().lstrip("-").strip()
        s = re.sub(r"^\d+\s*:\s*", "", s)
        if s:
            out.append(s.strip("'\""))
    return out or None


def discover_classes(root: Path):
    """
    What this dataset already calls its classes, from whatever file it keeps them in.

    Searched upwards as well as in place, because a YOLO dataset keeps data.yaml at its own
    root while the folder being labelled is usually a split inside it - train/, or one clip's
    folder several levels down. Only classes.txt in the selected folder wins outright, since
    that is the file this tool writes.
    """
    f = root / "classes.txt"
    if f.exists():
        names = [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]
        if names:
            return names, "classes.txt"
    here = root
    for up in range(4):
        if not inside(here, BASE):
            break
        for y in sorted(here.glob("*.yaml")) + sorted(here.glob("*.yml")):
            names = classes_from_yaml(y)
            if names:
                rel = y.name if up == 0 else f"{'../' * up}{y.name}"
                return names, rel
        nj = here / "notes.json"                   # what COCO-style exports leave behind
        if nj.exists():
            try:
                data = json.loads(nj.read_text())
                names = [c["name"] for c in data.get("categories", []) if c.get("name")]
                if names:
                    return names, ("notes.json" if up == 0 else f"{'../' * up}notes.json")
            except (ValueError, KeyError, TypeError):
                pass
        if here.parent == here:
            break
        here = here.parent
    if REMEMBERED.exists():
        names = [ln.strip() for ln in REMEMBERED.read_text().splitlines() if ln.strip()]
        if names:
            return names, "remembered"
    return [], None


def read_classes() -> list:
    return discover_classes(active_root())[0]


def classes_payload() -> dict:
    names, src = discover_classes(active_root())
    return {"classes": [{"id": i, "name": n, "color": PALETTE[i % len(PALETTE)]}
                        for i, n in enumerate(names)],
            "source": src}


# ---------------------------------------------------------------- labels

def read_boxes(lp: Path, w: int, h: int):
    if not lp.exists():
        return []
    out = []
    for line in lp.read_text().splitlines():
        t = line.split()
        if len(t) != 5:
            continue
        try:
            cls = int(float(t[0]))
            cx, cy, bw, bh = (float(v) for v in t[1:])
        except ValueError:
            continue
        out.append({"x0": round((cx - bw / 2) * w, 1), "y0": round((cy - bh / 2) * h, 1),
                    "x1": round((cx + bw / 2) * w, 1), "y1": round((cy + bh / 2) * h, 1),
                    "cls": cls})
    return out


def clamp(v, hi):
    return min(max(0.0, float(v)), float(hi))


def write_boxes(lp: Path, boxes, w: int, h: int) -> int:
    lines = []
    for b in boxes:
        # Clamp BOTH ends into the frame before ordering them. Clamping only the low end of
        # one and the high end of the other leaves a box that sits entirely past the edge
        # intact: max(0,1400)=1400 and min(1280,1500)=1280 sort to (1280,1400), and the file
        # then gets a centre of 1.05, outside the 0..1 a YOLO label is allowed to use.
        x0, x1 = sorted((clamp(b["x0"], w), clamp(b["x1"], w)))
        y0, y1 = sorted((clamp(b["y0"], h), clamp(b["y1"], h)))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        lines.append("%d %.6f %.6f %.6f %.6f"
                     % (max(0, int(b.get("cls", 0))),
                        (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
    lp.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def label_counts(d: Path, stem: str, wh=(0, 0)):
    """
    (has_label, n_boxes, {class: boxes of it}, [(class, longest side in px), ...]) for one
    frame, without loading the image.

    Per class rather than a set of ids: a frame with three gulls in it counts as three towards
    the bird total, and the class manager's "delete this class removes N boxes" has to be the
    number it will actually remove.

    The px sizes let the gallery filter by box size. Labels are normalised, so turning them
    back into pixels needs the image size; `wh` is the folder's, read once (see
    folder_image_size) rather than per frame, which would triple the cost of a scan.
    """
    lp = label_dir(d) / (stem + ".txt")
    if not lp.exists():
        return False, 0, {}, []
    W, H = wh
    n, cls, px = 0, {}, []
    for line in lp.read_text().splitlines():
        t = line.split()
        if len(t) != 5:
            continue
        n += 1
        try:
            c = int(float(t[0]))
            bw, bh = (float(t[3]) * W, float(t[4]) * H) if W else (0.0, 0.0)
            lo = max(bw, bh)
        except ValueError:
            continue
        cls[c] = cls.get(c, 0) + 1
        px.append((c, round(lo, 1), round(bw, 1), round(bh, 1)))   # class, longest side, w, h
    return True, n, cls, px


def status_of(has_label, n_boxes, name, rejected):
    if name in rejected:
        return "rejected"
    if not has_label:
        return "unassigned"
    return "annotated" if n_boxes else "null"


def redraw(d: Path, name: str, boxes):
    """Keep annotated/ and crops/ in step, but only if the folder already has them."""
    if not (d / "annotated").is_dir() and not (d / "crops").is_dir():
        return
    im = cv2.imread(str(image_dir(d) / name))
    if im is None:
        return
    h, w = im.shape[:2]
    for b in boxes:
        cv2.rectangle(im, (int(b["x0"]) - 2, int(b["y0"]) - 2),
                      (int(b["x1"]) + 2, int(b["y1"]) + 2), (0, 0, 255), 1)
    if (d / "annotated").is_dir():
        cv2.imwrite(str(d / "annotated" / name), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if (d / "crops").is_dir():
        C = 640
        if boxes:
            cx = sum((b["x0"] + b["x1"]) / 2 for b in boxes) / len(boxes)
            cy = sum((b["y0"] + b["y1"]) / 2 for b in boxes) / len(boxes)
        else:
            cx, cy = w / 2, h / 2
        X0 = int(max(0, min(cx - C / 2, w - C)))
        Y0 = int(max(0, min(cy - C / 2, h - C)))
        crop = np.full((C, C, 3), 114, np.uint8)
        piece = im[Y0:Y0 + C, X0:X0 + C]
        crop[:piece.shape[0], :piece.shape[1]] = piece
        cv2.imwrite(str(d / "crops" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])


def update_review(d: Path, name: str, n_boxes: int, width: float, note: str):
    f = d / "REVIEW.csv"
    if not f.exists():
        return
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    hit = False
    for r in rows:
        if r.get("image") == name:
            hit = True
            r.update(labelled="yes" if n_boxes else "no", score="",
                     box_w_px=int(width), found_by="labelled by hand", note=note)
    if not hit:
        rows.append(dict(image=name, labelled="yes" if n_boxes else "no", score="",
                         box_w_px=int(width), found_by="labelled by hand", note=note))
    with open(f, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows([{k: r.get(k, "") for k in FIELDS} for r in rows])


# ---------------------------------------------------------------- browsing

@app.get("/", response_class=HTMLResponse)
def index():
    return (HERE / "static" / "index.html").read_text()


@app.get("/api/state")
def state():
    return {"base": str(BASE), "root": str(ROOT) if ROOT else None,
            "model": bool(MODEL_PATH), "model_name": MODEL_INFO["name"],
            "model_source": MODEL_INFO["source"], "sources": sources(), "locked": LOCK_BASE}


def scan(d: Path) -> dict:
    """Does this directory hold images, and does it already have labels beside them?"""
    try:
        imgs = [p for p in image_dir(d).iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXT]
    except (PermissionError, OSError):
        return {"images": 0, "labelled": 0, "layout": None}
    if not imgs:
        return {"images": 0, "labelled": 0, "layout": None}
    ld = label_dir(d)
    labelled = sum(1 for p in imgs if (ld / (p.stem + ".txt")).exists())
    layout = ("images/ + labels/" if (d / "images").is_dir()
              else "images/<sub>/ + labels/<sub>/" if split_twin(d) is not None else "flat")
    return {"images": len(imgs), "labelled": labelled, "layout": layout}


@app.get("/api/browse")
def browse(path: str = ""):
    """Directories under `path`, each reporting whether it is worth opening."""
    d = Path(path).expanduser().resolve() if path else BASE.resolve()
    if not inside(d, BASE):
        raise HTTPException(400, "outside the browsable base")
    if not d.is_dir():
        raise HTTPException(404, "no such directory")
    # images/, labels/ and the rest are parts of THIS folder's layout, not folders you would
    # open on their own. Listed plainly they read as candidates, and images/ even reports
    # "0 labelled" because its labels are in the sibling directory, not inside it.
    parts = {"images": "the images of this folder", "labels": "the labels of this folder",
             "annotated": "review copies with boxes drawn on",
             "crops": "review crops"} if (d / "images").is_dir() else {}
    kids = []
    try:
        for p in sorted(d.iterdir(), key=lambda q: q.name.lower()):
            if not p.is_dir() or p.name.startswith(".") or p.name == SIDE:
                continue
            if p.name in parts:
                kids.append({"name": p.name, "path": str(p), "images": 0, "labelled": 0,
                             "layout": None, "deep_images": 0, "role": parts[p.name]})
                continue
            info = scan(p)
            # a folder with no images of its own may still be a parent of folders that have
            deep = 0
            if not info["images"]:
                try:
                    deep = sum(1 for q in p.rglob("*")
                               if q.is_file() and q.suffix.lower() in IMG_EXT)
                except (PermissionError, OSError):
                    deep = 0
            kids.append({"name": p.name, "path": str(p), **info, "deep_images": deep})
    except PermissionError:
        raise HTTPException(403, "not readable")
    return {"path": str(d), "parent": str(d.parent) if inside(d.parent, BASE) else None,
            "self": scan(d), "dirs": kids}


@app.post("/api/pick")
def pick_folder():
    """
    Open the desktop's own folder chooser and return what was picked.

    A browser cannot hand back a real filesystem path - <input webkitdirectory> gives file
    contents and no location, by design. But this server runs on the same machine as the
    browser, so it can open the native dialog itself. Tried in order of what desktops
    actually have: zenity (GNOME), kdialog (KDE), then tkinter.
    """
    import shutil as sh
    import subprocess
    start = str(ROOT or BASE)

    for argv in ([sh.which("zenity"), "--file-selection", "--directory",
                  "--title=Choose a folder to label", f"--filename={start}/"],
                 [sh.which("kdialog"), "--getexistingdirectory", start]):
        if not argv[0]:
            continue
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0 and r.stdout.strip():
            return {"path": r.stdout.strip()}
        if r.returncode in (1, 252):              # the person cancelled
            return {"path": None}

    try:
        import tkinter
        from tkinter import filedialog
        win = tkinter.Tk()
        win.withdraw()
        win.attributes("-topmost", True)
        got = filedialog.askdirectory(initialdir=start, title="Choose a folder to label")
        win.destroy()
        return {"path": got or None}
    except Exception:
        raise HTTPException(501, "no desktop folder dialog available - "
                                 "install zenity, or type the path instead")


class RootReq(BaseModel):
    path: str


@app.post("/api/base")
def set_base(req: RootReq):
    """
    Move the browsable base, without scanning anything.

    /api/browse stays bounded so a stray URL cannot walk the disk, but a folder chosen from the
    desktop dialog or typed in deliberately is allowed to land anywhere. This is how it gets
    there: widen first, then browse normally.
    """
    global BASE
    d = Path(req.path).expanduser().resolve()
    if not d.is_dir():
        raise HTTPException(404, f"no such directory: {d}")
    if not inside(d, BASE):
        if LOCK_BASE:
            raise HTTPException(400, f"outside the locked base ({BASE})")
        BASE = d.parent if d.parent != d else d
    return {"base": str(BASE)}


@app.post("/api/root")
def set_root(req: RootReq):
    """
    Select the folder to work in.

    Picking from the desktop dialog, or typing a path, is a deliberate act by whoever is at the
    keyboard, so it is allowed to land outside the current base and the base moves to its
    parent. Only --lock-base refuses, for anyone who wants the tool pinned to one tree. Casual
    browsing is still bounded: /api/browse never leaves the base.
    """
    global ROOT, BASE
    d = Path(req.path).expanduser().resolve()
    if not d.is_dir():
        raise HTTPException(404, f"no such directory: {d}")
    if not inside(d, BASE):
        if LOCK_BASE:
            raise HTTPException(400, f"outside the locked base ({BASE})")
        BASE = d.parent if d.parent != d else d
    ROOT = d
    return {"root": str(ROOT), "base": str(BASE), "folders": folders()}


@app.get("/api/folders")
def folders():
    """
    Every folder of images under the selected root, at any depth, plus the root itself.

    Frame folders arrive grouped in all sorts of ways - some sit directly under the root,
    others a level down inside "Mileisght frames on 2592x1944". A folder is named by its path
    relative to the root, which is what every other endpoint accepts.
    """
    root = active_root()
    seen, out = set(), []

    def add(d: Path):
        info = scan(d)
        if not info["images"] or d in seen:
            return
        seen.add(d)
        rel = "." if d == root else d.relative_to(root).as_posix()
        counts = {"unassigned": 0, "annotated": 0, "null": 0, "rejected": 0, "deleted": 0}
        dm = deleted_map(d)
        for name, _, _, _, st, _px in scan_frames(d):
            counts["deleted" if name in dm else st] += 1
        out.append({"name": rel, "count": info["images"], "layout": info["layout"], **counts})

    # images/ is half of its parent's layout, not a folder in its own right. Listing it
    # separately showed every dataset folder twice - once correctly with its labels, and once
    # as a flat folder where all 1,052 frames looked unassigned.
    skip = {"images", "labels", "annotated", "crops", SIDE}
    # The walk itself is the slow half on a big tree, and folders appear and vanish far more
    # rarely than labels change. The per-folder COUNTS still come from scan_frames, which is
    # keyed on directory mtime, so an edit shows up at once - only the shape of the tree is
    # held for a few seconds.
    hit = _WALK.get(str(root))
    if hit and time.monotonic() - hit[0] < WALK_TTL:
        dirs = hit[1]
    else:
        # images/ itself is skipped, but not what is inside it: datasets sorted by category
        # keep their frames in images/bird/, images/kite/... with labels/bird/ beside them.
        below = skip - {"images"}
        dirs = [p for p in sorted(root.rglob("*"))
                if p.is_dir() and not p.name.startswith(".") and p.name not in skip
                and not any(q in below or q.startswith(".") for q in p.relative_to(root).parts)]
        _WALK[str(root)] = (time.monotonic(), dirs)
    add(root)
    for p in dirs:
        add(p)
    return out


# ---------------------------------------------------------------- frames

@app.get("/api/classes")
def get_classes():
    return classes_payload()


def all_label_files():
    """Every label file under the selected root, both layouts."""
    root = active_root()
    out, seen = [], set()
    for f in folders():
        d = folder_dir(f["name"])
        ld = label_dir(d)
        for p in images_of(d):
            lp = ld / (p.stem + ".txt")
            if lp.exists() and lp not in seen:
                seen.add(lp)
                out.append(lp)
    return out


@app.get("/api/class-usage")
def class_usage():
    """How many boxes point at each class index, across the whole selected root."""
    use, files = {}, 0
    for f in folders():
        d = folder_dir(f["name"])
        for _name, has, _n, cls, _st, _px in scan_frames(d):
            if not has:
                continue
            files += 1
            for c, k in cls.items():
                use[c] = use.get(c, 0) + k
    return {"usage": use, "files": files}


class ClassItem(BaseModel):
    id: int | None = None          # the index this class had before, or null when it is new
    name: str


class ClassReq(BaseModel):
    classes: list[ClassItem]
    apply_to_labels: bool = False


@app.post("/api/classes")
def set_classes(req: ClassReq):
    """
    Save the class list, and - when asked - rewrite the labels to match.

    Classes are positional: a label file says `2 0.51 0.44 ...`, not `plane`. So renaming,
    reordering and deleting are not edits to a list of words, they change what every box
    already on disk means. Each item carries the index it HELD BEFORE, which is what makes the
    difference knowable: same id at a new position is a move, a new name on an old id is a
    rename, a missing id is a deletion. Without that the two are indistinguishable, and a
    rename gets treated as delete-plus-add.
    """
    names, ids, seen = [], [], set()
    for item in req.classes:
        n = item.name.strip().replace("\n", " ")
        if not n or n.lower() in seen:
            continue
        seen.add(n.lower())
        names.append(n)
        ids.append(item.id)
    if not names:
        raise HTTPException(400, "need at least one class")

    before = read_classes()
    try:                                          # carry this list to the next folder
        REMEMBERED.parent.mkdir(parents=True, exist_ok=True)
        REMEMBERED.write_text("".join(n + "\n" for n in names))
    except OSError:
        pass
    remap = {}                                   # old index -> new index, absent = deleted
    for new_i, old_i in enumerate(ids):
        if old_i is not None and 0 <= old_i < len(before):
            remap[old_i] = new_i
    dropped = [i for i in range(len(before)) if i not in remap]
    moved = [before[o] for o, n in remap.items() if o != n]

    changed_boxes = dropped_boxes = touched = 0
    if req.apply_to_labels and (dropped or moved):
        for lp in all_label_files():
            lines, hit = [], False
            for line in lp.read_text().splitlines():
                t = line.split()
                if len(t) != 5:
                    continue
                try:
                    c = int(float(t[0]))
                except ValueError:
                    continue
                if c in remap:
                    if remap[c] != c:
                        hit = True
                        changed_boxes += 1
                    lines.append(" ".join([str(remap[c])] + t[1:]))
                else:
                    hit = True
                    dropped_boxes += 1          # its class no longer exists: the box goes
            if hit:
                lp.write_text("\n".join(lines) + ("\n" if lines else ""))
                touched += 1

    if touched:
        _SCAN.clear()
    classes_file().write_text("".join(n + "\n" for n in names))
    out = classes_payload()
    out["warning"] = ""
    out["applied"] = {"files": touched, "moved": changed_boxes, "dropped": dropped_boxes}
    if (dropped or moved) and not req.apply_to_labels:
        bits = []
        if moved:
            bits.append(f"{len(moved)} class(es) changed index ({', '.join(moved[:4])})")
        if dropped:
            bits.append(f"{len(dropped)} deleted ({', '.join(before[i] for i in dropped[:4])})")
        out["warning"] = ("; ".join(bits) + " - labels on disk were left alone, so boxes "
                          "pointing at those indices now mean something else")
    return out


@app.get("/api/frames")
def frames(folder: str, status: str = "all", page: int = 1, per: int = 60, q: str = "",
           was: str = "", cls: str = "", clsall: int = 0, clsonly: int = 0,
           szlt: float = 0, szge: float = 0,
           wlt: float = 0, hlt: float = 0, wge: float = 0, hge: float = 0,
           group: int = 0, find: str = ""):
    """
    One page of a tab.

    With group=1, `folder` is a path PREFIX and the page gathers every image folder under it
    ("" for the whole root), in folder order. Every item names its own folder, since two
    folders can hold files of the same name. `find` opens the page that holds that frame. The Deleted tab is ordered most recently deleted first, and `was`
    narrows it to frames that were in a given state before they were deleted.

    `cls` (comma-separated class ids) and the size bounds filter on BOXES, not frames, and are
    applied together: a frame is shown when it holds at least one box that is of a wanted class
    AND inside the size band. Asking for "bird under 20 px" therefore finds the frames that have
    one, rather than every frame that happens to contain a bird somewhere and something small
    somewhere else.

    Size is the box's LONGEST SIDE in image pixels - max(w, h) after un-normalising against the
    folder's frame size.
    """
    if group:
        pre = folder.strip("/")
        members = [f["name"] for f in folders()
                   if pre in ("", ".") or f["name"] == pre or f["name"].startswith(pre + "/")]
        if not members:
            raise HTTPException(404, f"no image folders under: {folder}")
    else:
        members = [folder]
    items = []
    counts = {"all": 0, "unassigned": 0, "annotated": 0, "null": 0, "rejected": 0, "deleted": 0}
    was_counts = {"unassigned": 0, "annotated": 0, "null": 0, "rejected": 0}
    needle = q.strip().lower()
    want = {int(x) for x in cls.split(",") if x.strip().lstrip("-").isdigit()}
    # wlt/hlt and wge/hge are the custom W x H filter: "under 30 x 20" keeps boxes narrower than
    # 30 AND shorter than 20; "at least 30 x 20" keeps boxes at least 30 wide AND 20 tall. A
    # side left at 0 is not constrained.
    sized = bool(want) or any(v > 0 for v in (szlt, szge, wlt, hlt, wge, hge))
    # Tab counts follow the box filters: with "aerial_object, under 20 px" on, All says how many
    # frames match, not how many exist - otherwise a filter that worked looked like it did
    # nothing. `unfiltered` keeps the plain counts, for "289 of 652".
    unfiltered = dict(counts)
    for rel, d, notes, dm, name, _has, n, cls_, base, bpx in _rows(members):
        st = "deleted" if name in dm else base
        unfiltered[st] += 1
        unfiltered["all"] += 1
        if sized:
            hit = {c for c, p, bw, bh in bpx
                   if (not want or c in want)
                   and (szlt <= 0 or p < szlt) and (szge <= 0 or p >= szge)
                   and (wlt <= 0 or bw < wlt) and (hlt <= 0 or bh < hlt)
                   and (wge <= 0 or bw >= wge) and (hge <= 0 or bh >= hge)}
            # several classes ticked: any of them by default; clsall=1 wants every one
            if not hit or (clsall and want - hit):
                continue
            # clsonly=1: "only these" - a frame that also holds an unticked class is left out
            if clsonly and want and set(cls_) - want:
                continue
        counts[st] += 1
        counts["all"] += 1
        if st == "deleted":
            was_counts[base] += 1
        if needle and needle not in name.lower():
            continue
        if status not in ("all", st):
            continue
        if was and st == "deleted" and base != was:
            continue
        item = {"name": name, "folder": rel, "n": frame_no(name), "boxes": n, "status": st,
                "classes": sorted(cls_), "note": notes.get(name, ""),
                "maxpx": round(max((b[1] for b in bpx), default=0))}
        if st == "deleted":
            item.update(was=base, deleted_at=dm[name])
        items.append(item)
    if status == "deleted":
        items.sort(key=lambda it: -it["deleted_at"])          # newest first; stable within
    per = max(1, min(400, per))
    pages = max(1, (len(items) + per - 1) // per)
    if find:
        at = next((k for k, it in enumerate(items) if it["name"] == find), -1)
        if at >= 0:
            page = at // per + 1
    page = max(1, min(page, pages))
    return {"total": len(items), "page": page, "pages": pages, "per": per,
            "counts": counts, "unfiltered": unfiltered, "filtered": sized, "was_counts": was_counts,
            "group_folders": members if group else None,
            "items": items[(page - 1) * per: page * per]}


def _rows(members):
    """Every frame of the given folders, in order, with what frames() needs about its folder."""
    for rel in members:
        d = folder_dir(rel)
        notes = {}
        f = d / "REVIEW.csv"
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8-sig")):
                notes[r.get("image", "")] = r.get("note", "")
        dm = deleted_map(d)
        for row in scan_frames(d):
            yield (rel, d, notes, dm, *row)


def hex_bgr(h: str):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


@app.get("/api/thumb")
def thumb(request: Request, folder: str, name: str, w: int = 320, ann: int = 1):
    """
    A card-sized copy, with the boxes drawn on by default.

    Drawing them matters: a wall of bare thumbnails tells you an image is annotated but not
    whether the box is in the right place, which is the thing worth seeing at a glance.
    """
    d = folder_dir(folder)
    p = image_dir(d) / name
    if not p.exists():
        raise HTTPException(404, "no such frame")
    w = max(80, min(640, w))
    lp = label_dir(d) / (Path(name).stem + ".txt")
    lstamp = lp.stat().st_mtime_ns if (ann and lp.exists()) else 0
    key = hashlib.sha1(f"{p}|{p.stat().st_mtime_ns}|{w}|{ann}|{lstamp}".encode()).hexdigest()
    # The key already covers both mtimes, so the answer for a given URL+ETag can never go
    # stale: an edited label changes the key. That lets the browser keep the picture and skip
    # the request entirely, which is the difference between a page of 60 cards redrawing
    # instantly and re-fetching 60 files every time a tab is clicked.
    etag = f'"{key}"'
    headers = {"ETag": etag, "Cache-Control": "private, max-age=86400"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    cached = THUMB_CACHE / key[:2] / (key + ".jpg")
    if cached.exists():
        return FileResponse(cached, media_type="image/jpeg", headers=headers)
    im = cv2.imread(str(p))
    if im is None:
        raise HTTPException(415, "unreadable image")
    h0, w0 = im.shape[:2]
    scale = w / w0
    small = cv2.resize(im, (w, max(1, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)
    if ann:
        for b in read_boxes(lp, w0, h0):
            col = hex_bgr(PALETTE[b["cls"] % len(PALETTE)])
            x0, y0 = int(b["x0"] * scale), int(b["y0"] * scale)
            x1, y1 = int(b["x1"] * scale), int(b["y1"] * scale)
            # a 6 px drone shrinks to nothing on a card, so tiny boxes get a reticle instead
            if x1 - x0 < 6 and y1 - y0 < 6:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                cv2.rectangle(small, (cx - 7, cy - 7), (cx + 7, cy + 7), col, 1)
            else:
                cv2.rectangle(small, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), col, 2)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(buf.tobytes())
    except OSError:
        pass
    return Response(buf.tobytes(), media_type="image/jpeg", headers=headers)


@app.get("/api/image")
def image(folder: str, name: str, enhance: int = 0, clip: float = 4.0):
    d = folder_dir(folder)
    p = image_dir(d) / name
    if not p.exists():
        raise HTTPException(404, "no such frame")
    if not enhance:
        return FileResponse(p, media_type="image/jpeg")
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if enhance == 2:
        # High pass: the frame minus its own blurred self, so only what differs from its LOCAL
        # surroundings survives. CLAHE and the brightness slider both work on the whole frame,
        # which is why a faint object lying on a smooth sky gradient stays invisible under them -
        # the gradient is far larger than the object. Subtracting the background removes the
        # gradient and leaves the object. Dark-on-sky is the usual case, so the sign is chosen to
        # make dark objects bright; the gain is set from the frame so hazy and clear skies both
        # come out readable. Looking only - nothing is written back.
        f = g.astype(np.float32)
        hp = cv2.GaussianBlur(f, (0, 0), 7) - f
        # Scale from the NOISE, not from the strongest edge in the frame. A percentile of the
        # whole frame is dominated by wires and the skyline, which drives the gain down until
        # the faint object disappears again - the bug this view exists to fix. A robust sigma
        # puts sky noise near black and saturates anything several sigma above it.
        sigma = 1.4826 * float(np.median(np.abs(hp))) + 1e-3
        v = np.clip(hp * (128.0 / (6.0 * sigma)) + 16.0, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)
    else:
        cl = cv2.createCLAHE(clipLimit=max(1.0, clip), tileGridSize=(8, 8))
        out = cv2.cvtColor(cl.apply(g), cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.get("/api/label")
def get_label(folder: str, name: str):
    d = folder_dir(folder)
    im = cv2.imread(str(image_dir(d) / name))
    if im is None:
        raise HTTPException(404, "no such frame")
    h, w = im.shape[:2]
    lp = label_dir(d) / (Path(name).stem + ".txt")
    # the frames either side in the folder's name order, whatever tab or page is showing -
    # "copy the previous frame's labels" means the previous file, not the previous card
    order = [r[0] for r in scan_frames(d)]
    try:
        k = order.index(name)
    except ValueError:
        k = -1
    prev = order[k - 1] if k > 0 else None
    nxt = order[k + 1] if 0 <= k < len(order) - 1 else None
    return {"w": int(w), "h": int(h), "boxes": read_boxes(lp, w, h),
            "has_label": lp.exists(), "rejected": name in rejected_set(d),
            "deleted": name in deleted_map(d), "prev": prev, "next": nxt}


class SaveReq(BaseModel):
    folder: str
    name: str
    boxes: list
    note: str = ""


@app.post("/api/label")
def save_label(req: SaveReq):
    d = folder_dir(req.folder)
    im = cv2.imread(str(image_dir(d) / req.name))
    if im is None:
        raise HTTPException(404, "no such frame")
    h, w = im.shape[:2]
    lp = label_dir(d, make=True) / (Path(req.name).stem + ".txt")
    n = write_boxes(lp, req.boxes, w, h)
    widest = max((b["x1"] - b["x0"] for b in req.boxes), default=0)
    redraw(d, req.name, req.boxes)
    forget_scan(d)
    update_review(d, req.name, n, widest,
                  req.note or ("" if n else "nothing in frame - marked by hand"))
    return {"ok": True, "boxes": n}


class StatusReq(BaseModel):
    folder: str
    names: list
    status: str                 # "rejected" to reject, "unassigned" to undo, "null" to mark


@app.post("/api/status")
def set_status(req: StatusReq):
    d = folder_dir(req.folder)
    rj = rejected_set(d)
    changed = 0
    for name in req.names:
        if not (image_dir(d) / name).exists():
            continue
        if req.status == "rejected":
            rj.add(name)
        else:
            rj.discard(name)
            if req.status == "null":
                lp = label_dir(d, make=True) / (Path(name).stem + ".txt")
                lp.write_text("")
                redraw(d, name, [])
                update_review(d, name, 0, 0, "nothing in frame - marked by hand")
            elif req.status == "unassigned":
                lp = label_dir(d) / (Path(name).stem + ".txt")
                if lp.exists():
                    lp.unlink()
        changed += 1
    forget_scan(d)
    write_rejected(d, rj)
    return {"ok": True, "changed": changed}


class DelReq(BaseModel):
    folder: str
    names: list = []
    all_deleted: bool = False          # act on everything in the Deleted tab...
    was: str = ""                      # ...narrowed the same way the tab is filtered
    q: str = ""


def deleted_names(d: Path, req: "DelReq") -> list:
    """The names a request means: its own list, or the whole (filtered) Deleted tab."""
    dm = deleted_map(d)
    if not req.all_deleted:
        return list(req.names)
    needle = req.q.strip().lower()
    base = {name: st for name, _, _, _, st, _px in scan_frames(d)}
    return [n for n in dm
            if (not req.was or base.get(n) == req.was)
            and (not needle or needle in n.lower())]


@app.post("/api/trash")
def trash_frames(req: DelReq):
    """Soft delete: mark the frames deleted. Nothing on disk is touched."""
    d = folder_dir(req.folder)
    dm = deleted_map(d)
    now = time.time()
    moved = 0
    for name in req.names:
        if name in dm or not (image_dir(d) / name).exists():
            continue
        dm[name] = now
        moved += 1
    write_deleted(d, dm)
    return {"ok": True, "moved": moved}


@app.post("/api/untrash")
def untrash_frames(req: DelReq):
    """Restore: the frame goes back to whatever state it was in before it was deleted."""
    d = folder_dir(req.folder)
    names = deleted_names(d, req)
    dm = deleted_map(d)
    restored = sum(1 for n in names if dm.pop(n, None) is not None)
    write_deleted(d, dm)
    return {"ok": True, "restored": restored}


@app.post("/api/delete")
def delete_frames(req: DelReq):
    """Delete forever: removes the image, its label and annotated/crops copies from disk."""
    d = folder_dir(req.folder)
    ld = label_dir(d)
    req.names = deleted_names(d, req)
    dm = deleted_map(d)
    removed = 0
    for name in req.names:
        dm.pop(name, None)
        stem = Path(name).stem
        for p in (image_dir(d) / name, ld / (stem + ".txt"),
                  d / "annotated" / name, d / "crops" / name):
            if p.exists() and p.is_file():
                p.unlink()
        removed += 1
    f = d / "REVIEW.csv"
    if f.exists():
        rows = [r for r in csv.DictReader(open(f, encoding="utf-8-sig"))
                if r.get("image") not in set(req.names)]
        with open(f, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows([{k: r.get(k, "") for k in FIELDS} for r in rows])
    forget_scan(d)
    rj = rejected_set(d) - set(req.names)
    write_rejected(d, rj)
    write_deleted(d, dm)
    return {"ok": True, "removed": removed}


# ---------------------------------------------------------------- assistance

class AiReq(BaseModel):
    folder: str
    name: str
    use: str = "all"            # "all" | "model" | "coco" | "imaging"


_models: dict = {}              # loaded detectors, by key, kept for the life of the server


def have_ultralytics() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def coco_path() -> Path:
    return COCO_CACHE / COCO_WEIGHTS


def load_detector(key: str):
    """Your model ("model") or COCO ("coco"), loaded once on first use. COCO's weights are
    downloaded into the cache the first time - never into model/."""
    if key in _models:
        return _models[key]
    from ultralytics import YOLO
    import torch
    if key == "coco":
        COCO_CACHE.mkdir(parents=True, exist_ok=True)
        if not coco_path().exists():
            cwd = os.getcwd()
            try:
                os.chdir(COCO_CACHE)
                YOLO(COCO_WEIGHTS)                  # fetches it from the Ultralytics release
            finally:
                os.chdir(cwd)
        weights = str(coco_path())
    else:
        weights = MODEL_PATH
        key = "model:" + str(MODEL_PATH)
        if key in _models:
            return _models[key]
        for k in [k for k in _models if k.startswith("model:")]:   # one own model in memory
            del _models[k]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _models[key] = (YOLO(weights), 0 if torch.cuda.is_available() else "cpu")
    return _models[key]


def sources() -> dict:
    """What AI assist can run right now, and why not when it cannot - for the source picker."""
    ul = have_ultralytics()
    why_ul = "Ultralytics is not installed - pip install -r requirements-ai.txt"
    if NO_MODELS:
        off = "started with --no-model"
        return {"model": {"ok": False, "why": off}, "coco": {"ok": False, "why": off}}
    model = ({"ok": False, "why": "no .pt in model/ - add one there"}
             if not MODEL_PATH else
             {"ok": ul, "why": "" if ul else why_ul, "name": MODEL_INFO["name"],
              "from": MODEL_INFO["source"]})
    coco = {"ok": ul, "why": "" if ul else why_ul, "name": COCO_WEIGHTS,
            "downloaded": coco_path().exists()}
    return {"model": model, "coco": coco}


def model_files() -> list:
    """Every .pt in model/, in natural name order (v18-epoch-9 before v18-epoch-15), plus the
    file given with --model if it lives elsewhere. Read fresh each time, so a file dropped into
    model/ shows up without a restart."""
    out = []
    if MODEL_INFO.get("source") == "given" and MODEL_PATH:
        out.append(Path(MODEL_PATH))
    if MODEL_DIR.is_dir():
        out += sorted((q for q in MODEL_DIR.glob("*.pt") if q.is_file()), key=lambda q: name_key(q.name))
    seen, res = set(), []
    for q in out:
        if str(q.resolve()) not in seen:
            seen.add(str(q.resolve())); res.append(q)
    return res


def _from(q: Path) -> str:
    return "model/" if q.resolve().parent == MODEL_DIR.resolve() else "given"


@app.get("/api/models")
def list_models():
    cur = str(Path(MODEL_PATH).resolve()) if MODEL_PATH else None
    return {"current": MODEL_INFO["name"] if MODEL_PATH else None,
            "models": [{"name": q.name, "size": q.stat().st_size, "mtime": q.stat().st_mtime,
                        "from": _from(q),
                        "current": str(q.resolve()) == cur} for q in model_files()]}


class ModelReq(BaseModel):
    name: str


@app.post("/api/model")
def set_model(req: ModelReq):
    """Switch the weights "Your model" runs. Loaded on the next AI assist press."""
    global MODEL_PATH
    if NO_MODELS:
        raise HTTPException(409, "started with --no-model")
    for q in model_files():
        if q.name == req.name:
            MODEL_PATH = str(q.resolve())
            MODEL_INFO.update(name=q.name, source=_from(q))
            return {"ok": True, "sources": sources()}
    raise HTTPException(404, f"no {req.name} in model/")


@app.post("/api/ai")
def ai(req: AiReq):
    """Candidates from three independent sources. Suggestions only - nothing is written."""
    d = folder_dir(req.folder)
    ps = images_of(d)
    names = [p.name for p in ps]
    if req.name not in names:
        raise HTTPException(404, "no such frame")
    i = names.index(req.name)
    g = cv2.imread(str(ps[i]), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise HTTPException(415, "unreadable image")
    H, W = g.shape
    out, notes = [], []

    src = sources()
    found = []                                      # model results: always listed first
    want = {"all": ("model", "coco"), "model": ("model",), "coco": ("coco",)}.get(req.use, ())
    for key in want:
        if not src[key]["ok"]:
            if req.use == key:                      # asked for this one specifically
                notes.append(f"{key} unavailable: {src[key]['why']}")
            continue
        try:
            first = key == "coco" and not src["coco"]["downloaded"]
            m, dev = load_detector(key)
            if first:
                notes.append(f"COCO weights downloaded once ({COCO_WEIGHTS}), kept in {COCO_CACHE}")
            r = m.predict(str(ps[i]), imgsz=1280, conf=0.05, iou=0.5, verbose=False, device=dev)[0]
            if r.boxes is not None and len(r.boxes):
                for xy, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                    r.boxes.cls.tolist()):
                    found.append({"box": [round(float(v), 1) for v in xy], "src": key,
                                  "label": str(m.names.get(int(k), int(k))),
                                  "score": round(float(c), 4)})
        except Exception as e:
            notes.append(f"{key} unavailable: {type(e).__name__}: {e}"[:160])
    if req.use in ("model", "coco"):
        found.sort(key=lambda o: -o["score"])
        return {"w": int(W), "h": int(H), "candidates": found[:60], "notes": notes}

    if 0 < i < len(ps) - 1:
        a = cv2.imread(str(ps[i - 1]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(ps[i + 1]), cv2.IMREAD_GRAYSCALE)
        if a is not None and b is not None and a.shape == g.shape == b.shape:
            dd = np.minimum(a.astype(np.int16) - g, b.astype(np.int16) - g)
            dd = cv2.GaussianBlur(np.clip(dd, 0, 255).astype(np.uint8), (3, 3), 0)
            thr = max(6, int(np.percentile(dd, 99.9)))
            nn, _, st, _ = cv2.connectedComponentsWithStats((dd > thr).astype(np.uint8), 8)
            for k in range(1, nn):
                x, y, w, h, area = (int(v) for v in st[k])
                if 3 <= max(w, h) <= 260 and area >= 4:
                    out.append({"box": [x, y, x + w, y + h], "src": "motion",
                                "score": round(float(dd[y:y + h, x:x + w].max()) / 255, 3)})

    e = _clahe.apply(g).astype(np.float32)
    bg = cv2.GaussianBlur(e, (0, 0), 11)
    sq = cv2.GaussianBlur(e * e, (0, 0), 11)
    sd = np.sqrt(np.maximum(sq - bg * bg, 1.0))
    for z, tag in (((bg - e) / sd, "dark"), ((e - bg) / sd, "bright")):
        thr = max(3.5, float(np.percentile(z, 99.95)))
        nn, _, st, _ = cv2.connectedComponentsWithStats((z > thr).astype(np.uint8), 8)
        for k in range(1, nn):
            x, y, w, h, area = (int(v) for v in st[k])
            if 3 <= max(w, h) <= 260 and area >= 6 and max(w, h) / max(1, min(w, h)) <= 6:
                out.append({"box": [x, y, x + w, y + h], "src": tag,
                            "score": round(float(z[y:y + h, x:x + w].max()) / 20, 3)})

    # Model results first - your own model, then COCO - then motion and
    # contrast finds. Scores are not comparable across the two (a probability vs a contrast
    # measure), so one list sorted by score buried a model's 0.34 under 0.5 motion blobs.
    # your model first, then COCO, each by score
    found.sort(key=lambda o: (o["src"] != "model", -o["score"]))
    out.sort(key=lambda o: -o["score"])
    found = found[:40]
    return {"w": int(W), "h": int(H), "candidates": found + out[:max(0, 60 - len(found))],
            "notes": notes}


class SnapReq(BaseModel):
    folder: str
    name: str
    x: float
    y: float
    rad: int = 70


@app.post("/api/snap")
def snap(req: SnapReq):
    """Turn a click into a box that hugs whatever is there, so labels stay tight."""
    d = folder_dir(req.folder)
    g = cv2.imread(str(image_dir(d) / req.name), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise HTTPException(404, "no such frame")
    H, W = g.shape
    sx, sy, rad = int(req.x), int(req.y), max(18, int(req.rad))
    x0, y0 = max(0, sx - rad), max(0, sy - rad)
    x1, y1 = min(W, sx + rad), min(H, sy + rad)
    e = _clahe.apply(g[y0:y1, x0:x1]).astype(np.float32)
    bg = cv2.GaussianBlur(e, (0, 0), 9)
    sq = cv2.GaussianBlur(e * e, (0, 0), 9)
    sd = np.sqrt(np.maximum(sq - bg * bg, 1.0))
    best = None
    for z in ((bg - e) / sd, (e - bg) / sd):
        for q in (99.0, 97.0, 94.0, 90.0):
            m = cv2.morphologyEx((z > float(np.percentile(z, q))).astype(np.uint8),
                                 cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            nn, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, nn):
                x, y, w, h, a = (int(v) for v in st[i])
                if max(w, h) < 3 or max(w, h) > 2 * rad or a < 4:
                    continue
                dist = float(np.hypot(x0 + x + w / 2 - sx, y0 + y + h / 2 - sy))
                if dist > rad * 0.8:
                    continue
                sc = a / (1 + dist / 12.0)
                if best is None or sc > best[0]:
                    best = (sc, x0 + x, y0 + y, w, h)
            if best:
                break
        if best:
            break
    if best is None:
        return {"box": None}
    _, x, y, w, h = (float(v) for v in best)
    return {"box": [x, y, x + w, y + h]}


def pick_model(explicit, off):
    """
    Which weights AI assist uses, first match wins:

      1. --model / LABELLER_MODEL, if given
      2. the first *.pt in model/, in natural name order
    Any other .pt in model/ can be picked in the browser (AI assist -> Your model file).
    Natural order: v18-epoch-9.pt comes before v18-epoch-15.pt.
    COCO (an Ultralytics YOLO11 trained on the 80 COCO classes) is a separate source in AI
    assist, downloaded on first use, so it is there with or without a model of your own.

    The model itself is only loaded on the first press of AI assist, so startup stays fast.
    """
    global NO_MODELS
    if off:
        NO_MODELS = True
        MODEL_INFO.update(name=None, source="none")
        return None
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            sys.exit(f"--model: no such file: {p}")
        MODEL_INFO.update(name=p.name, source="given")
        return str(p.resolve())
    if MODEL_DIR.is_dir():
        pts = sorted((q for q in MODEL_DIR.glob("*.pt") if q.is_file()), key=lambda q: name_key(q.name))
        if pts:
            MODEL_INFO.update(name=pts[0].name, source="model/")
            return str(pts[0])
    MODEL_INFO.update(name=None, source="none")     # no model of your own: COCO still is one
    return None


def main():
    global BASE, ROOT, MODEL_PATH, LOCK_BASE
    ap = argparse.ArgumentParser(description="Local web labeller for folders of frames.")
    ap.add_argument("--root", type=Path, default=None,
                    help="folder to open with (otherwise pick one in the browser)")
    ap.add_argument("--base", type=Path, default=None,
                    help="where the folder browser starts (default: your home)")
    ap.add_argument("--lock-base", action="store_true",
                    help="refuse to open any folder outside --base")
    ap.add_argument("--model", default=None,
                    help="YOLO weights for AI assist (default: the first .pt in model/ by "
                         "name; any other can be picked in the browser)")
    ap.add_argument("--no-model", action="store_true",
                    help="AI assist without any model: motion and contrast only")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.root is not None and not args.root.is_dir():
        sys.exit(f"no such directory: {args.root}")
    BASE = (args.base or (args.root.resolve().parent if args.root else Path.home())).resolve()
    if not BASE.is_dir():
        sys.exit(f"no such directory: {BASE}")
    if args.root is not None:
        ROOT = args.root.resolve()
        if not inside(ROOT, BASE):
            sys.exit(f"--root must sit inside --base ({BASE})")
    MODEL_PATH = pick_model(args.model, args.no_model)
    LOCK_BASE = args.lock_base

    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    import uvicorn
    print(f"base   {BASE}")
    print(f"root   {ROOT or 'none yet - pick a folder in the browser'}")
    print(f"model  {MODEL_INFO['name'] or 'none in model/'}  ({MODEL_INFO['source']})"
          f"   coco {'off' if NO_MODELS else COCO_WEIGHTS}")
    print(f"open   http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
