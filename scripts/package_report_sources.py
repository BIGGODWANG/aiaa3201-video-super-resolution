"""Archive only active report sources and their recursively referenced assets."""
from pathlib import Path
import re
from package_final_release import write_zip
def main():
    root=Path(__file__).resolve().parents[1];files={};seen=set()
    def add(p):
        p=p.resolve();assert p.is_file(),p;name=p.relative_to(root).as_posix()
        if name in seen:return
        seen.add(name);files[name]=p
        if p.suffix=='.tex':
            for n in re.findall(r'\\(?:widefig|includegraphics(?:\[[^\]]+\])?|input)\{([^}]+)\}',p.read_text(encoding='utf-8-sig')):
                if '#' in n:continue
                q=root/'report'/n
                if not q.suffix:q=q.with_suffix('.tex')
                add(q)
    for name in ['main.tex','main_zh.tex','evidence_zh.tex','final_references.bib','cvpr.sty','ieeenat_fullname.bst','README.md']:add(root/'report'/name)
    write_zip('report_sources.zip',files,'Current English/Chinese report and visual evidence LaTeX sources, with every referenced figure/input and project-relative paths. Extract at a fresh root and build from report/ with pdflatex or xelatex and bibtex; requires a TeX/CJK font installation.')
if __name__=='__main__':main()
