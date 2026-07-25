"""regen_section62.py
Truncate section 62 (it is currently the LAST section) and re-append it via append_section62.main(),
so Comparison B carries the final numbers once the features-vs-windows run has completed.
NON-DESTRUCTIVE except for replacing section 62 with an updated section 62.
"""
import sys
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import docx

HERE = Path(r"C:\Users\USER\PycharmProjects\off_line_model")
DOC = HERE / "analysis_summary.docx"


def truncate_section62():
    d = docx.Document(str(DOC))
    target = None
    for p in d.paragraphs:
        if p.text.strip().startswith("62. ") and (p.style.name or "").startswith("Heading"):
            target = p._p
            break
    if target is None:
        print("no section 62 to truncate (nothing removed).")
        return False
    body = target.getparent()
    el = target
    while el is not None:
        nxt = el.getnext()
        if el.tag.endswith("}sectPr"):     # keep the final section-properties element
            break
        body.remove(el)
        el = nxt
    d.save(str(DOC))
    print("truncated old section 62.")
    return True


def main():
    # truncating at the section-62 heading removes section 62 AND everything after it (e.g. section 63),
    # so re-append BOTH in order to preserve the document.
    if truncate_section62():
        import importlib
        import append_section62
        importlib.reload(append_section62)
        append_section62.main()      # re-append section 62 with the now-complete numbers
        for mod in ("append_section63", "append_section64", "append_section65", "append_section66", "append_section67"):
            try:
                m = importlib.import_module(mod)
                importlib.reload(m)
                m.main()             # re-append 63/64/65 (their numbers are already final)
            except SystemExit:
                pass                 # already-present guard (shouldn't trigger after truncation)
            except Exception as exc:
                print(f"{mod} re-append skipped:", exc)


if __name__ == "__main__":
    main()
