import re
from dataclasses import dataclass, asdict
from pathlib import Path

MAX_CHUNK_CHARS = 1200 #每个chunk最长为1200字


def _chunk_one_file(md_path):
    pass


@dataclass
class Chunk:
    chunk_id: str #稳定ID
    doc:str  #文档名
    section:str #章节标题
    text:str  #chunk全文

    """转为字典格式"""
    def to_dict(self) -> dict:
        return asdict(self)

def chunk_markdown_dir(kb_dir:Path) -> list[Chunk]:
    """扫描目录下所有.md文件,逐一切分并汇总"""
    chunks: list[Chunk] = []
    for md_path in kb_dir.glob('*.md'):
        chunks.extend(_chunk_one_file(md_path))
    return chunks

def _chunk_one_file(md_path:Path) -> list[Chunk]:
    """切分单个Markdown文件"""
    raw = md_path.read_text(encoding='utf-8')
    doc_name = md_path.stem         #去掉扩展名
    sections = _split_by_h2(raw)    #按二级标题切分

    out: list[Chunk] = []
    for idx,(section_title,section_body) in enumerate(sections):
        text = section_body.strip()
        if not text:
            continue

        if len(text) <= MAX_CHUNK_CHARS:   #短章节直接生成一个chunk
            out.append(_make_chunk(doc_name, section_title, text,idx,0))
            continue

        for sub_idx,piece in enumerate(_split_long(text)):
            out.append(_make_chunk(doc_name,section_title,piece,idx,sub_idx))
    return out

def _split_by_h2(raw:str) -> list[tuple[str, str]]:
    """返回[(section_title,section_body)]"""
    lines = raw.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_body:list[str] = []

    for line in lines:
        if line.startswith("# ") and not sections and not current_body:
            current_title = line[2:].strip() + ".概览"
            continue
        if line.startswith("## "):
            if current_body:
                sections.append((current_title or "概览",current_body))
            current_title = line[3:].strip()
            current_body = []
            continue
        current_body.append(line)

    if current_body:
        sections.append((current_title or "概览",current_body))

    return [(t,"\n".join(b).strip()) for t,b in sections]

def _split_long(raw:str) -> list[str]:
    """按段落贪心打包到MAX_CHUNK_CHARS"""
    paragraphs = re.split(r'\n\s*\n',raw)
    pieces: list[str] = []
    buf:list[str] = []
    buf_len = 0
    for p in paragraphs:
        p=p.strip()
        if not p:
            continue
        if buf and buf_len + len(p) + 2< MAX_CHUNK_CHARS:
            pieces.append("\n\n".join(buf))
            buf=[p]
            buf_len = len(p)
        else:
            buf.append(p)
            buf_len += len(p) +2
    if buf:
        pieces.append("\n\n".join(buf))
    return pieces

def _make_chunk(doc:str, section:str, text:str,sub_idx:int,idx:int) -> Chunk:
    chunk_id = f"{doc}#{idx:02d}-{sub_idx:02d}"
    body = f"[{doc} {section}]\n{text}"
    return Chunk(chunk_id=chunk_id,doc=doc,section=section,text=body)
