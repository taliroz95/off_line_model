"""truncate_from68.py - truncate at the '68. ' heading (removes 68-73) and re-append the full tail
with figures embedded, plus new subsection 73.3 and section 74, in order. NON-DESTRUCTIVE except for
replacing 68-73 with 68-74."""
import sys
import importlib
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"
CHAIN = ["append_section68", "append_section69", "append_section70", "append_section71",
         "append_section72", "append_section73", "append_section73_3", "append_section74"]


def truncate_at(prefix):
    d = docx.Document(str(DOC))
    target = None
    for p in d.paragraphs:
        if p.text.strip().startswith(prefix) and (p.style.name or "").startswith("Heading"):
            target = p._p
            break
    if target is None:
        print(f"no heading '{prefix}'; nothing truncated.")
        return False
    body = target.getparent()
    el = target
    while el is not None:
        nxt = el.getnext()
        if el.tag.endswith("}sectPr"):
            break
        body.remove(el)
        el = nxt
    d.save(str(DOC))
    print(f"truncated from '{prefix}' to end.")
    return True


def main():
    sys.path.insert(0, str(HERE))
    if truncate_at("68. "):
        for mod in CHAIN:
            try:
                m = importlib.import_module(mod)
                importlib.reload(m)
                m.main()
            except SystemExit as e:
                print(f"{mod}: {e}")
            except Exception as exc:
                print(f"{mod} FAILED: {exc}")


if __name__ == "__main__":
    main()
