"""truncate_from70.py - remove sections 71,72,73 (they were appended out of order because 70 failed),
then re-append 70,71,72,73 in the correct order. Truncates at the first level-1 heading beginning
'71. '. NON-DESTRUCTIVE except for replacing 71-73 with 70-73 in order."""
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


def truncate_at(prefix):
    d = docx.Document(str(DOC))
    target = None
    for p in d.paragraphs:
        if p.text.strip().startswith(prefix) and (p.style.name or "").startswith("Heading"):
            target = p._p
            break
    if target is None:
        print(f"no heading '{prefix}' found; nothing truncated.")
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
    if truncate_at("71. "):
        for mod in ("append_section70", "append_section71", "append_section72", "append_section73"):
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
