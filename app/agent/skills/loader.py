import re
from dataclasses import field
from pydantic.dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillMeta:
    """Skill 元数据"""
    name:str
    description:str
    path:Path
    body:str=""
    _body_loaded:bool=field(default=False,repr=False)

    def load_body(self)->str:
        """加载完整的SKILL.md body(指令部分)"""
        if not self._body_loaded:
            raw = (self.path / "SKILL.md").read_text(encoding="utf-8")
            self.body= _parse_body(raw)
            self._body_loaded=True
        return self.body

def _parse_body(content:str)->str:
    """提取frontmatter之后的Markdown body"""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?",content,re.DOTALL)
    if match:
        return content[match.end():].strip()
    return content.strip()

def _parse_frontmatter(content:str)->dict:
    """解析YAML frontmatter"""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n",content,re.DOTALL)
    if not match:
        return {}

    result = {}
    current_key=None
    current_value_lines:list[str]=[]

    for line in (match.group(1).strip().splitlines()):
        if ":" in line and not line.startswith(" "):
            if current_key is not None:
                result[current_key]="".join(current_value_lines).strip()
            key,_,value = line.partition(":")
            current_key=key.strip()
            current_value_lines = [value.strip()] if value.strip() else []
        elif current_key is not None:
            current_value_lines.append(line.strip())
    if current_key is not None:
        result[current_key]="".join(current_value_lines).strip()

    return result

class SkillManager:
    """Skill管理器:发现,注册,加载Skills"""

    def __init__(self,skills_dir:str="app/agent/skills/definitions",enabled:bool=True):
        self.skills_dir = Path(skills_dir)
        self.enabled = enabled
        self._skills:dict[str,SkillMeta]={}

        if self.enabled:
            self._discover()

    @property
    def skill_count(self)->int:
        return len(self._skills)

    @property
    def skill_name(self)->list[str]:
        return list(self._skills.keys())

    def get_catalog(self) ->list[dict]:
        """返回skill catalog"""
        return[
            {"name":s.name,"description":s.description}
            for s in self._skills.values()
        ]

    def build_catalog_prompt(self) -> str:
        """构建注入system prompt的skill catalog文本"""
        if not self.enabled and not self._skills:
            return ""

        lines = [
            "\n\n##可用技能(Skills)",
            "以下是你可用使用的专业技能,当用户的问题匹配某个技能的适用场景时",
             "调用 `load_skill` 工具加载该技能的详细指令，然后按指令流程处理。\n",
        ]

        for skill in self._skills.values():
            lines.append(f"- **{skill.name}**: {skill.description}")

        lines.append("\n### 技能使用方式")
        lines.append("1. 判断用户问题是否匹配某个技能的描述")
        lines.append('2. 如果匹配，调用 `load_skill(skill_name="技能名")` 加载完整指令')
        lines.append("3. 按加载的指令流程处理用户问题，使用已有工具完成具体操作")
        lines.append("4. 如果不匹配任何技能，照常回答即可，不必强行使用技能")

        return "\n".join(lines)

    def load_skill(self,skill_name:str)->dict:
        """加载指定skill的完整指令。供load_skill工具调用"""
        if not self.enabled:
            return {"success":False,"error":"技能系统未启用"}

        skill = self._skills.get(skill_name)
        if not skill:
            available=",".join(self._skills.keys()) or "无"
            return {
                "success":False,
                "error":f"未找到技能[{skill_name}],可用技能:{available}"
            }

        body = skill.load_body()
        return{
            "success":True,
            "skill_name":skill_name,
            "instructions":body,
        }

    def _discover(self) -> None:
        """扫描Skills目录,解析所有的SKILL.md的frontmatter"""
        if not self.skills_dir.exists():
            return

        for skill_dir in sorted(self.skills_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = Path(skill_dir) / "SKILL.md"
            if not skill_file.exists():
                continue

            content = skill_file.read_text(encoding="utf-8")
            meta = _parse_frontmatter(content)

            name = meta.get("name","")
            description = meta.get("description","")
            if not name or not description:
                continue

            self._skills[name] = SkillMeta(
                name=name,description=description,path=skill_dir,
            )