from enum import Enum, auto
from typing import List, Union, Optional, Set, Any
from Kripke import KripkeStructure

class CTLType(Enum):
    """枚举类型，表示CTL公式的不同类型"""
    ATOM = auto()      # 原子命题
    NOT = auto()       # 否定
    AND = auto()       # 合取
    OR = auto()        # 析取
    IMPLIES = auto()   # 蕴含
    EQUIVALENCE = auto()  # 等价
    AX = auto()        # 全称路径算子
    EX = auto()        # 存在路径算子
    AF = auto()        # 全称未来算子
    EF = auto()        # 存在未来算子
    AG = auto()        # 全称全局算子
    EG = auto()        # 存在全局算子
    AU = auto()        # 全称直到算子
    EU = auto()        # 存在直到算子
    AR = auto()        # 全称释放算子
    ER = auto()        # 存在释放算子
    AW = auto()        # 全称弱直到算子
    EW = auto()        # 存在弱直到算子

class CTLFormula:
    """表示CTL公式的类"""
    
    def __init__(self, formula_type: CTLType, *args: Union[str, 'CTLFormula']):
        """
        初始化CTL公式
        
        Args:
            formula_type: 公式类型
            *args: 公式的参数，可以是原子命题字符串或其他CTLFormula对象
        """
        self.type = formula_type
        self.args = list(args)
        
        # 实例级原子命题集合，默认包含布尔常量
        self.atomic_propositions: Set[str] = {"true", "false"}
        
        # 验证参数数量
        self._validate_args()
        
        # 如果是原子命题并且为字符串，则注册到实例级原子命题集合
        if self.type == CTLType.ATOM and self.args and isinstance(self.args[0], str):
            self.atomic_propositions.add(self.args[0])
        # 如果有子公式，合并子公式中的原子命题集合到当前实例
        for arg in self.args:
            if isinstance(arg, CTLFormula):
                # 合并子节点实例中记录的原子命题（若有）
                self.atomic_propositions.update(arg.atomic_propositions)
    
    def _validate_args(self):
        """验证参数数量是否正确"""
        arg_counts = {
            CTLType.ATOM: 1,
            CTLType.NOT: 1,
            CTLType.AND: 2,
            CTLType.OR: 2,
            CTLType.IMPLIES: 2,
            CTLType.EQUIVALENCE: 2,
            CTLType.AX: 1,
            CTLType.EX: 1,
            CTLType.AF: 1,
            CTLType.EF: 1,
            CTLType.AG: 1,
            CTLType.EG: 1,
            CTLType.AU: 2,
            CTLType.EU: 2,
            CTLType.AR: 2,
            CTLType.ER: 2,
            CTLType.AW: 2,
            CTLType.EW: 2,
        }
        
        expected_count = arg_counts.get(self.type)
        if expected_count is not None and len(self.args) != expected_count:
            raise ValueError(f"{self.type} 需要 {expected_count} 个参数，但提供了 {len(self.args)} 个")
    
    @classmethod
    def atom(cls, prop: str) -> 'CTLFormula':
        """创建原子命题"""
        formula = cls(CTLType.ATOM, prop)
        # 将新原子注册到实例级集合（true/false 已默认存在）
        formula.atomic_propositions.add(prop)
        return formula
    
    @classmethod
    def not_(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建否定公式"""
        return cls(CTLType.NOT, formula)
    
    @classmethod
    def and_(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建合取公式"""
        return cls(CTLType.AND, left, right)
    
    @classmethod
    def or_(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建析取公式"""
        return cls(CTLType.OR, left, right)
    
    @classmethod
    def implies(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建蕴含公式"""
        return cls(CTLType.IMPLIES, left, right)
    
    @classmethod
    def equivalence(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建等价公式"""
        return cls(CTLType.EQUIVALENCE, left, right)
    
    @classmethod
    def ax(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建全称路径算子公式"""
        return cls(CTLType.AX, formula)
    
    @classmethod
    def ex(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建存在路径算子公式"""
        return cls(CTLType.EX, formula)
    
    @classmethod
    def af(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建全称未来算子公式"""
        return cls(CTLType.AF, formula)
    
    @classmethod
    def ef(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建存在未来算子公式"""
        return cls(CTLType.EF, formula)
    
    @classmethod
    def ag(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建全称全局算子公式"""
        return cls(CTLType.AG, formula)
    
    @classmethod
    def eg(cls, formula: 'CTLFormula') -> 'CTLFormula':
        """创建存在全局算子公式"""
        return cls(CTLType.EG, formula)
    
    @classmethod
    def au(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建全称直到算子公式"""
        return cls(CTLType.AU, left, right)
    
    @classmethod
    def eu(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建存在直到算子公式"""
        return cls(CTLType.EU, left, right)
    
    @classmethod
    def ar(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建全称释放算子公式"""
        return cls(CTLType.AR, left, right)
    
    @classmethod
    def er(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建存在释放算子公式"""
        return cls(CTLType.ER, left, right)
    
    @classmethod
    def aw(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建全称弱直到算子公式"""
        return cls(CTLType.AW, left, right)
    
    @classmethod
    def ew(cls, left: 'CTLFormula', right: 'CTLFormula') -> 'CTLFormula':
        """创建存在弱直到算子公式"""
        return cls(CTLType.EW, left, right)
    
    def get_all_atomic_propositions(self) -> Set[str]:
        """返回当前实例的所有原子命题集合（递归聚合，包含默认的 true，去掉 false）"""
        # 优先使用递归聚合的方法，包含全部叶子命题
        atoms = set(self.get_atomic_propositions())
        # 始终包含 true
        atoms.add("true")
        # 移除 false 以符合预期（若存在）
        atoms.discard("false")
        return atoms
    
    @classmethod
    def parse_from_string(cls, formula_str: str) -> 'CTLFormula':
        """从字符串解析CTL公式"""
        # 检查是否包含原子命题集合
        if ';' in formula_str:
            formula_part, atoms_part = formula_str.split(';', 1)
            atoms = [atom.strip() for atom in atoms_part.split(',')]
        else:
            formula_part = formula_str
            atoms = []
        
        # 去除所有空白字符
        formula_part = formula_part.replace(" ", "")
        
        # 创建一个临时公式对象用于收集原子命题
        temp_formula = cls(CTLType.ATOM, "true")
        
        # 确保原子命题集合中始终包含 true 和 false
        temp_formula.atomic_propositions.add("false")
        
        # 添加从字符串中解析的原子命题
        for atom in atoms:
            if atom:  # 确保不是空字符串
                temp_formula.atomic_propositions.add(atom)
        
        # 递归解析函数
        def parse_recursive(formula_str: str) -> CTLFormula:
            # 如果是原子命题
            if not formula_str.startswith(("!", "&", "|", "->", "<->", "AX", "EX", "AF", "EF", "AG", "EG", "AU", "EU", "AR", "ER", "AW", "EW")):
                # 将原子命题添加到临时公式的原子命题集合中
                temp_formula.atomic_propositions.add(formula_str)
                return cls.atom(formula_str)
            
            # 处理否定
            if formula_str.startswith("!("):
                # 找到匹配的右括号
                balance = 1
                end_pos = 2
                while end_pos < len(formula_str) and balance > 0:
                    if formula_str[end_pos] == '(':
                        balance += 1
                    elif formula_str[end_pos] == ')':
                        balance -= 1
                    end_pos += 1
                
                inner_str = formula_str[2:end_pos-1]
                inner_formula = parse_recursive(inner_str)
                return cls.not_(inner_formula)
            
            # 处理二元操作符
            for op, op_len, method in [
                ("&", 1, cls.and_),
                ("|", 1, cls.or_),
                ("->", 2, cls.implies),
                ("<->", 3, cls.equivalence),
                ("AX", 2, cls.ax),
                ("EX", 2, cls.ex),
                ("AF", 2, cls.af),
                ("EF", 2, cls.ef),
                ("AG", 2, cls.ag),
                ("EG", 2, cls.eg),
                ("AU", 2, cls.au),
                ("EU", 2, cls.eu),
                ("AR", 2, cls.ar),
                ("ER", 2, cls.er),
                ("AW", 2, cls.aw),
                ("EW", 2, cls.ew)
            ]:
                if formula_str.startswith(op + "("):
                    # 找到匹配的右括号
                    balance = 1
                    end_pos = op_len + 1
                    while end_pos < len(formula_str) and balance > 0:
                        if formula_str[end_pos] == '(':
                            balance += 1
                        elif formula_str[end_pos] == ')':
                            balance -= 1
                        end_pos += 1
                    
                    inner_str = formula_str[op_len+1:end_pos-1]
                    
                    # 对于一元操作符
                    if op in ["!", "AX", "EX", "AF", "EF", "AG", "EG"]:
                        inner_formula = parse_recursive(inner_str)
                        return method(inner_formula)
                    
                    # 对于二元操作符，需要分割两个参数
                    balance = 0
                    split_pos = 0
                    for i, char in enumerate(inner_str):
                        if char == '(':
                            balance += 1
                        elif char == ')':
                            balance -= 1
                        elif char == ',' and balance == 0:
                            split_pos = i
                            break
                    
                    left_str = inner_str[:split_pos]
                    right_str = inner_str[split_pos+1:]
                    
                    left_formula = parse_recursive(left_str)
                    right_formula = parse_recursive(right_str)
                    
                    return method(left_formula, right_formula)
            
            # 如果没有匹配的操作符，可能是原子命题
            # 将原子命题添加到临时公式的原子命题集合中
            temp_formula.atomic_propositions.add(formula_str)
            return cls.atom(formula_str)
        
        # 解析公式
        formula = parse_recursive(formula_part)
        
        # 将临时公式收集的原子命题复制到最终公式中
        formula.atomic_propositions = temp_formula.atomic_propositions
        
        return formula
    
    def __str__(self) -> str:
        """返回公式的前缀表达式字符串表示"""
        if self.type == CTLType.ATOM:
            return self.args[0]
        elif self.type == CTLType.NOT:
            return f"!({self.args[0]})"
        elif self.type == CTLType.AND:
            return f"&({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.OR:
            return f"|({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.IMPLIES:
            return f"->({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.EQUIVALENCE:
            return f"<->({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.AX:
            return f"AX({self.args[0]})"
        elif self.type == CTLType.EX:
            return f"EX({self.args[0]})"
        elif self.type == CTLType.AF:
            return f"AF({self.args[0]})"
        elif self.type == CTLType.EF:
            return f"EF({self.args[0]})"
        elif self.type == CTLType.AG:
            return f"AG({self.args[0]})"
        elif self.type == CTLType.EG:
            return f"EG({self.args[0]})"
        elif self.type == CTLType.AU:
            return f"AU({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.EU:
            return f"EU({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.AR:
            return f"AR({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.ER:
            return f"ER({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.AW:
            return f"AW({self.args[0]},{self.args[1]})"
        elif self.type == CTLType.EW:
            return f"EW({self.args[0]},{self.args[1]})"
        else:
            return str(self.type)
    
    def __repr__(self) -> str:
        """返回公式的详细表示"""
        return f"CTLFormula({self.type}, {self.args})"
    
    def __eq__(self, other) -> bool:
        """判断两个CTL公式是否相等"""
        if not isinstance(other, CTLFormula):
            return False
        return self.type == other.type and self.args == other.args
    
    def __hash__(self) -> int:
        """返回公式的哈希值"""
        return hash((self.type, tuple(self.args)))
    
    def get_atomic_propositions(self) -> set:
        """获取公式中所有的原子命题"""
        if self.type == CTLType.ATOM:
            return {self.args[0]}
        else:
            result = set()
            for arg in self.args:
                if isinstance(arg, CTLFormula):
                    result.update(arg.get_atomic_propositions())
            return result
    
    def is_state_formula(self) -> bool:
        """判断是否为状态公式"""
        return self.type not in [CTLType.AX, CTLType.EX, CTLType.AF, CTLType.EF, 
                                 CTLType.AG, CTLType.EG, CTLType.AU, CTLType.EU,
                                 CTLType.AR, CTLType.ER, CTLType.AW, CTLType.EW]
    
    def is_path_formula(self) -> bool:
        """判断是否为路径公式"""
        return not self.is_state_formula()
    
    def to_minimal_operators(self) -> 'CTLFormula':
        """将公式转换为最小算子集合"""
        # 保存原始原子命题集合，去掉 false
        original_atoms = self.get_all_atomic_propositions() - {"false"}
        
        # 如果已经是原子命题，直接返回
        if self.type == CTLType.ATOM:
            result = self
            # 确保原子命题集合正确
            result.atomic_propositions = original_atoms | {"true"}
            return result
        
        # 递归转换子公式
        if self.type == CTLType.NOT:
            result = CTLFormula.not_(self.args[0].to_minimal_operators())
        elif self.type == CTLType.AND:
            result = CTLFormula.and_(self.args[0].to_minimal_operators(), self.args[1].to_minimal_operators())
        elif self.type == CTLType.OR:
            # 使用德摩根定律: p | q 等价于 !(!p & !q)
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            result = CTLFormula.not_(CTLFormula.and_(not_p, not_q))
        elif self.type == CTLType.IMPLIES:
            # p -> q 等价于 !p | q，再转换为 !(!(!p) & !q)
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            not_not_p = CTLFormula.not_(not_p)
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            result = CTLFormula.not_(CTLFormula.and_(not_not_p, not_q))
        elif self.type == CTLType.EQUIVALENCE:
            # p <-> q 等价于 (p -> q) & (q -> p)
            p_implies_q = CTLFormula.implies(self.args[0].to_minimal_operators(), self.args[1].to_minimal_operators()).to_minimal_operators()
            q_implies_p = CTLFormula.implies(self.args[1].to_minimal_operators(), self.args[0].to_minimal_operators()).to_minimal_operators()
            result = CTLFormula.and_(p_implies_q, q_implies_p)
        elif self.type == CTLType.AX:
            # AX p 等价于 !EX !p
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            ex_not_p = CTLFormula.ex(not_p)
            result = CTLFormula.not_(ex_not_p)
        elif self.type == CTLType.EX:
            result = CTLFormula.ex(self.args[0].to_minimal_operators())
        elif self.type == CTLType.AF:
            # AF p 等价于 !EG !p
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            eg_not_p = CTLFormula.eg(not_p)
            result = CTLFormula.not_(eg_not_p)
        elif self.type == CTLType.EF:
            # EF p 等价于 E[true U p]
            true = CTLFormula.atom("true")
            result = CTLFormula.eu(true, self.args[0].to_minimal_operators())
        elif self.type == CTLType.AG:
            # AG p 等价于 !EF !p
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            ef_not_p = CTLFormula.ef(not_p).to_minimal_operators()
            result = CTLFormula.not_(ef_not_p)
        elif self.type == CTLType.EG:
            result = CTLFormula.eg(self.args[0].to_minimal_operators())
        elif self.type == CTLType.AU:
            # A[p U q] 等价于 !(E[!q U (!p & !q)] | EG !q
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            not_p_and_not_q = CTLFormula.and_(not_p, not_q)
            e_not_q_u_not_p_and_not_q = CTLFormula.eu(not_q, not_p_and_not_q)
            eg_not_q = CTLFormula.eg(not_q)
            or_expr = CTLFormula.or_(e_not_q_u_not_p_and_not_q, eg_not_q).to_minimal_operators()
            result = CTLFormula.not_(or_expr)
        elif self.type == CTLType.EU:
            result = CTLFormula.eu(self.args[0].to_minimal_operators(), self.args[1].to_minimal_operators())
        elif self.type == CTLType.AR:
            # A[p R q] 等价于 !E[!p U !q]
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            result = CTLFormula.not_(CTLFormula.eu(not_p, not_q))
        elif self.type == CTLType.ER:
            # E[p R q] 等价于 !A[!p U !q]
            not_p = CTLFormula.not_(self.args[0].to_minimal_operators())
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            a_not_p_u_not_q = CTLFormula.au(not_p, not_q).to_minimal_operators()
            result = CTLFormula.not_(a_not_p_u_not_q)
        elif self.type == CTLType.AW:
            # A[p W q] 等价于 A[!q U (p & q)] | AG p
            not_q = CTLFormula.not_(self.args[1].to_minimal_operators())
            p_and_q = CTLFormula.and_(self.args[0].to_minimal_operators(), self.args[1].to_minimal_operators())
            a_not_q_u_p_and_q = CTLFormula.au(not_q, p_and_q).to_minimal_operators()
            ag_p = CTLFormula.ag(self.args[0].to_minimal_operators()).to_minimal_operators()
            result = CTLFormula.or_(a_not_q_u_p_and_q, ag_p)
        elif self.type == CTLType.EW:
            # E[p W q] 等价于 E[p U q] | EG p
            e_p_u_q = CTLFormula.eu(self.args[0].to_minimal_operators(), self.args[1].to_minimal_operators())
            eg_p = CTLFormula.eg(self.args[0].to_minimal_operators())
            result = CTLFormula.or_(e_p_u_q, eg_p).to_minimal_operators()
        else:
            result = self
        
        # 确保转换后的公式保留原始原子命题集合（除了 false）
        result.atomic_propositions = original_atoms | {"true"}
        return result
    
    def at(self, index: int) -> Optional['CTLFormula']:
        """按照先序遍历的顺序索引子公式（从0开始）"""
        if index < 0 or index >= len(self):
            return None
        
        # 收集所有节点到一个列表中
        nodes = []
        
        # 辅助函数，用于先序遍历收集节点
        def collect_nodes(formula: 'CTLFormula'):
            nonlocal nodes
            nodes.append(formula)
            for arg in formula.args:
                if isinstance(arg, CTLFormula):
                    collect_nodes(arg)
        
        collect_nodes(self)
        
        # 返回指定索引的节点
        if index < len(nodes):
            return nodes[index]
        return None
    
    def __len__(self) -> int:
        """返回公式的长度（语法树中的节点数量）"""
        if self.type == CTLType.ATOM:
            return 1
        else:
            # 对于复合公式，长度为 1 加上所有子公式的长度
            return 1 + sum(len(arg) if isinstance(arg, CTLFormula) else 0 for arg in self.args)
    
    def model_check(self, ks: 'KripkeStructure') -> Set[Any]:
        """
        对给定的 KripkeStructure 执行经典 CTL 模型检测（返回满足公式的状态集）
        算法参考 main.tex 的 Labeling 算法，通过转换为最小算子集合并递归+不动点计算实现。
        """
        # 将公式转换为最小算子集合，便于实现固定的运算子集合
        min_formula = self.to_minimal_operators()

        def sat(formula: 'CTLFormula') -> Set[Any]:
            # ATOM
            if formula.type == CTLType.ATOM:
                p = formula.args[0]
                if p == "true":
                    return set(ks.states)
                if p == "false":
                    return set()
                # 常规原子命题
                return {s for s in ks.states if p in ks.get_labels(s)}

            # NOT
            if formula.type == CTLType.NOT:
                sub = sat(formula.args[0])
                return set(ks.states) - sub

            # AND
            if formula.type == CTLType.AND:
                left = sat(formula.args[0])
                right = sat(formula.args[1])
                return left & right

            # EX
            if formula.type == CTLType.EX:
                sub = sat(formula.args[0])
                res = set()
                for s in ks.states:
                    for succ in ks.successors(s):
                        if succ in sub:
                            res.add(s)
                            break
                return res

            # EG (fixed point)
            if formula.type == CTLType.EG:
                sub = sat(formula.args[0])
                W = set(sub)
                while True:
                    W_old = set(W)
                    newW = {s for s in W_old if any(succ in W_old for succ in ks.successors(s))}
                    # 保证只保留原本在 sub 的那些状态
                    W = W_old & newW
                    if W == W_old:
                        break
                return W

            # EU (E[φ1 U φ2])
            if formula.type == CTLType.EU:
                left = sat(formula.args[0])
                right = sat(formula.args[1])
                W = set(right)
                while True:
                    W_old = set(W)
                    expansion = {s for s in left if any(succ in W_old for succ in ks.successors(s))}
                    W = W_old | expansion
                    if W == W_old:
                        break
                return W

            # 其他算子（若未被转换为最小算子集合），备用：先转换后再计算
            # 此处保证任何复杂算子都能通过转换处理
            alt = formula.to_minimal_operators()
            if alt is not formula:
                return sat(alt)
            # 如果未识别算子，返回空集作为保守解
            return set()

        return sat(min_formula)

    def holds_on(self, ks: 'KripkeStructure') -> bool:
        """判断公式是否在 KripkeStructure 的所有初始状态上成立"""
        sat_states = self.model_check(ks)
        return all(s in sat_states for s in ks.initials)
    
if __name__ == "__main__":
    # 测试代码：读取并解析 formulas.txt 中的公式
    formulas_file = "data\\LBT\\formulas.txt"
    
    try:
        with open(formulas_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # 分割公式字符串和原子命题列表
                parts = line.split(';')
                if len(parts) != 2:
                    print(f"跳过格式不正确的行: {line}")
                    continue
                
                formula_str, atoms_str = parts
                atoms = atoms_str.split(',')
                
                print(f"原始公式字符串: {formula_str}")
                print(f"原子命题: {atoms}")
                
                # 解析公式字符串
                try:
                    formula = CTLFormula.parse_from_string(line)  # 使用整行，包含原子命题
                    print(f"解析后的公式: {formula}")
                    print(f"解析后的原子命题集合: {formula.get_all_atomic_propositions()}")
                    print(f"公式长度: {len(formula)}")

                    f2 = formula.to_minimal_operators()
                    print(f"转换为最小算子集合后的公式: {f2}")
                    print(f"最小算子集合公式的原子命题集合: {f2.get_all_atomic_propositions()}")
                    print(f"最小算子集合公式的长度: {len(f2)}")
                except Exception as e:
                    print(f"解析公式时出错: {e}")
                
                print("-" * 50)
    except FileNotFoundError:
        print(f"找不到文件: {formulas_file}")
    except Exception as e:
        print(f"读取文件时出错: {e}")
    
    # 测试 to_minimal_operators 方法
    print("\n测试 to_minimal_operators 方法:")
    test_formulas = [
        CTLFormula.atom("p"),
        CTLFormula.not_(CTLFormula.atom("p")),
        CTLFormula.and_(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.or_(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.implies(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.equivalence(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.ax(CTLFormula.atom("p")),
        CTLFormula.ex(CTLFormula.atom("p")),
        CTLFormula.af(CTLFormula.atom("p")),
        CTLFormula.ef(CTLFormula.atom("p")),
        CTLFormula.ag(CTLFormula.atom("p")),
        CTLFormula.eg(CTLFormula.atom("p")),
        CTLFormula.au(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.eu(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.ar(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.er(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.aw(CTLFormula.atom("p"), CTLFormula.atom("q")),
        CTLFormula.ew(CTLFormula.atom("p"), CTLFormula.atom("q"))
    ]
    
    for i, formula in enumerate(test_formulas):
        minimal = formula.to_minimal_operators()
        print(f"{i+1}. 原公式: {formula}")
        print(f"   最小算子集合: {minimal}")
        print()
    
    # 测试 at 方法
    print("\n测试 at 方法:")
    # 创建一个复杂的嵌套公式用于测试
    complex_formula = CTLFormula.and_(
        CTLFormula.atom("p"),
            CTLFormula.and_(
            CTLFormula.or_(
                CTLFormula.atom("q"),
                CTLFormula.and_(
                    CTLFormula.atom("r"),
                    CTLFormula.ex(CTLFormula.atom("s"))
                )
            ),
            CTLFormula.ax(CTLFormula.atom("t"))
        )
    )
    
    print(f"复杂公式: {complex_formula}")
    print(f"公式长度: {len(complex_formula)}")
    
    # 测试 at 方法
    for i in range(len(complex_formula)):
        node = complex_formula.at(i)
        if node:
            print(f"索引 {i}: {node}")
        else:
            print(f"索引 {i}: None")
    
    print(
    # 新增：模型检测简短单元测试
    "\n模型检测 简短单元测试:")

    # 示例 1: EX(p)
    ks1 = KripkeStructure()
    ks1.add_state(0); ks1.add_state(1)
    ks1.add_initial(0)
    ks1.add_transition(0, 1)
    ks1.set_label(1, {"p"})
    form_ex = CTLFormula.ex(CTLFormula.atom("p"))  # EX p
    print("ks1:", ks1.pretty())
    print("Formula:", form_ex)
    print("Sat states:", sorted(list(form_ex.model_check(ks1))))
    print("Holds on initial states?", form_ex.holds_on(ks1))
    print("-" * 50)

    # 示例 2: EG(p) 在自环所有状态上
    ks2 = KripkeStructure()
    ks2.add_state(0)
    ks2.add_initial(0)
    ks2.add_transition(0, 0)
    ks2.set_label(0, {"p"})
    form_eg = CTLFormula.eg(CTLFormula.atom("p"))  # EG p
    print("ks2:", ks2.pretty())
    print("Formula:", form_eg)
    print("Sat states:", sorted(list(form_eg.model_check(ks2))))
    print("Holds on initial states?", form_eg.holds_on(ks2))
    print("-" * 50)

    # 示例 3: E[p U q]
    ks3 = KripkeStructure()
    ks3.add_state(0); ks3.add_state(1); ks3.add_state(2)
    ks3.add_initial(0)
    ks3.add_transition(0, 1)
    ks3.add_transition(1, 2)
    ks3.set_label(0, {"p"})
    ks3.set_label(1, {"p"})
    ks3.set_label(2, {"q"})
    form_eu = CTLFormula.eu(CTLFormula.atom("p"), CTLFormula.atom("q"))  # E[p U q]
    print("ks3:", ks3.pretty())
    print("Formula:", form_eu)
    print("Sat states:", sorted(list(form_eu.model_check(ks3))))
    print("Holds on initial states?", form_eu.holds_on(ks3))
    print("-" * 50)

    # 示例 4: 组合公式 AG(AF(p)) 应该转为最小算子进行检查
    ks4 = KripkeStructure()
    ks4.add_state(0); ks4.add_state(1)
    ks4.add_initial(0)
    ks4.add_transition(0, 1); ks4.add_transition(1, 0)
    ks4.set_label(0, {"p"})
    # AG(AF(p)) 等价于 !EF !AF(p) 等，直接使用 parse_from_string 或构造：
    form_agaf = CTLFormula.parse_from_string("AG(AF(p));p")
    print("ks4:", ks4.pretty())
    print("Formula:", form_agaf)
    print("Sat states:", sorted(list(form_agaf.model_check(ks4))))
    print("Holds on initial states?", form_agaf.holds_on(ks4))
    print("-" * 50)