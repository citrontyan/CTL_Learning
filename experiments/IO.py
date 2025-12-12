from typing import Any, Dict, Iterable, Set, Tuple, Optional, List

from CTL import CTLFormula
from Kripke import KripkeStructure

def _parse_initials(line: str) -> Set[int]:
    """解析初始状态行，例如 '0' 或 '0,1'"""
    line = line.strip()
    if not line:
        return set()
    return {int(x.strip()) for x in line.split(',') if x.strip()}

def _parse_label_lines(lines: List[str]) -> Dict[int, Set[str]]:
    """解析 labels 块，返回 state -> set(props)"""
    labeling: Dict[int, Set[str]] = {}
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        # 格式: "idx:prop1,prop2" 或 "idx:"
        if ':' in ln:
            idx_str, props_str = ln.split(':', 1)
            try:
                idx = int(idx_str.strip())
            except ValueError:
                continue
            props = {p.strip() for p in props_str.split(',') if p.strip()}
            labeling[idx] = props
        else:
            # 兼容：只给出 state id 的情况（不常见）
            try:
                idx = int(ln)
                labeling[idx] = set()
            except ValueError:
                continue
    return labeling

def _parse_trans_lines(lines: List[str]) -> List[Tuple[int, int]]:
    """解析 transitions 块，返回边列表 (src,dst)"""
    transitions: List[Tuple[int, int]] = []
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        # 每行一个边，格式 "src,dst"
        parts = [p.strip() for p in ln.split(',') if p.strip()]
        if len(parts) >= 2:
            try:
                src = int(parts[0])
                dst = int(parts[1])
                transitions.append((src, dst))
            except ValueError:
                continue
    return transitions

def read_from_file(filepath: str) -> Tuple[List[Tuple[KripkeStructure, int]], Optional[CTLFormula]]:
    """
    从文件读取样本集和 CTL 公式
    返回: (dataset, formula)
    dataset: list of tuples (KripkeStructure, label) label in {1,0}
    """
    lines = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for raw in f:
            lines.append(raw.rstrip('\n'))

    # 处理行，去掉 BOM 与尾部空行
    while lines and lines[-1].strip() == '':
        lines.pop()

    i = 0
    n = len(lines)
    dataset: List[Tuple[KripkeStructure, int]] = []
    group = 'pos'  # 'pos' or 'neg'
    # 当前读取单个样本
    while i < n:
        # 如果遇到连续三行 '---'，则到达分组边界或公式开始
        if lines[i].strip() == '---':
            # count consecutive '---'
            j = i
            while j < n and lines[j].strip() == '---':
                j += 1
            count = j - i + 1 # 包括上一个样本最后被跳过的 '---'
            i = j
            # 三连 '---' 表示从 pos->neg 或 neg->formula
            if count >= 3:
                if group == 'pos':
                    group = 'neg'
                    continue
                else:
                    # 已经在 neg 组，再次三连 '---' 意味着公式开始
                    break
            # 否则继续读取（样本内分隔）
            continue

        # 读取 initial 行
        initial_line = lines[i].strip()
        i += 1
        # skip expected '---'
        if i < n and lines[i].strip() == '---':
            i += 1
        # 读取 label 块
        label_lines: List[str] = []
        while i < n and lines[i].strip() != '---':
            label_lines.append(lines[i])
            i += 1
        # skip separator '---'
        if i < n and lines[i].strip() == '---':
            i += 1
        # 读取 transition 块
        trans_lines: List[str] = []
        while i < n and lines[i].strip() != '---':
            trans_lines.append(lines[i])
            i += 1
        # skip final '---' of sample
        if i < n and lines[i].strip() == '---':
            i += 1

        # 解析 sample 内容并构建 KripkeStructure
        initials = _parse_initials(initial_line)
        labeling = _parse_label_lines(label_lines)
        transitions = _parse_trans_lines(trans_lines)

        ks = KripkeStructure()
        # 添加所有 states appear in labeling, transitions, initials
        all_states = set(initials)
        all_states.update(labeling.keys())
        for s,p in labeling.items():
            all_states.update([s])
        for src,dst in transitions:
            all_states.add(src)
            all_states.add(dst)
        # add states
        for s in all_states:
            ks.add_state(s)
        for s in initials:
            ks.add_initial(s)
        for s, props in labeling.items():
            ks.set_label(s, props)
        for src,dst in transitions:
            ks.add_transition(src, dst)

        # 添加到 dataset，group 决定 label
        label = 1 if group == 'pos' else 0
        dataset.append((ks, label))

    # i 指向组分隔后的下一个行，剩余内容为公式文本（或空）
    # 收集剩余非空内容并合并为公式字符串
    formula_lines = []
    while i < n:
        if lines[i].strip() != '':
            formula_lines.append(lines[i].strip())
        i += 1
    formula = None
    if formula_lines:
        # 取第一非空行为公式字符串
        formula_str = formula_lines[0]
        try:
            formula = CTLFormula.parse_from_string(formula_str)
        except Exception:
            # 解析失败则把原始字符串保留为 None
            formula = None

    for ks, label in dataset:
        assert formula.holds_on(ks) == (label == 1), "样本标签与公式验证结果不符！"

    return dataset, formula

# 示例：在 main CLI 里使用 read_from_file 读取样本并打印简要信息
if __name__ == "__main__":
    filepath = "data\\LBT\\f_01-nm_010-sm_005.sp"
    dataset, phi = read_from_file(filepath)
    print(f"读取 {len(dataset)} 个样本, 公式: {phi}")
    pos = sum(1 for _, y in dataset if y==1)
    neg = sum(1 for _, y in dataset if y==0)
    print(f"正样本: {pos}, 负样本: {neg}")

