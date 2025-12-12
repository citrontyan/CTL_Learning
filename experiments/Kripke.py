from typing import Set, Dict, Iterable, Optional, Tuple, List, Any
import torch

class KripkeStructure:
	"""表示 Kripke 结构：S, S0, R, L
	属性:
		- states: 状态集合
		- initials: 初始状态集合（subset of states）
		- transitions: dict[src] -> set(dst)
		- labeling: dict[state] -> set(propositions)
	"""
	def __init__(
		self,
		states: Optional[Iterable[Any]] = None,
		initials: Optional[Iterable[Any]] = None,
		transitions: Optional[Iterable[Tuple[Any, Any]]] = None,
		labeling: Optional[Dict[Any, Iterable[str]]] = None
	):
		self.states: Set[Any] = set(states) if states is not None else set()
		self.initials: Set[Any] = set(initials) if initials is not None else set()
		self.transitions: Dict[Any, Set[Any]] = {}
		self.labeling: Dict[Any, Set[str]] = {}
		
		if transitions is not None:
			for src, dst in transitions:
				self.add_transition(src, dst)
		if labeling is not None:
			for s, props in labeling.items():
				self.set_label(s, set(props))
	
	def add_state(self, state: Any) -> None:
		self.states.add(state)
		self.labeling.setdefault(state, set())
		self.transitions.setdefault(state, set())
	
	def add_initial(self, state: Any) -> None:
		self.add_state(state)
		self.initials.add(state)
	
	def add_transition(self, src: Any, dst: Any) -> None:
		# 自动确保状态存在
		self.add_state(src)
		self.add_state(dst)
		self.transitions.setdefault(src, set()).add(dst)
	
	def set_label(self, state: Any, props: Iterable[str]) -> None:
		self.add_state(state)
		self.labeling[state] = set(props)
	
	def add_label(self, state: Any, prop: str) -> None:
		self.add_state(state)
		self.labeling.setdefault(state, set()).add(prop)
	
	def remove_label(self, state: Any, prop: str) -> None:
		if state in self.labeling:
			self.labeling[state].discard(prop)
	
	def get_labels(self, state: Any) -> Set[str]:
		return set(self.labeling.get(state, set()))
	
	def successors(self, state: Any) -> Set[Any]:
		return set(self.transitions.get(state, set()))
	
	def predecessors(self, state: Any) -> Set[Any]:
		return {s for s, dsts in self.transitions.items() if state in dsts}
	
	def is_initial(self, state: Any) -> bool:
		return state in self.initials
	
	def labeled_states(self, prop: str) -> Set[Any]:
		return {s for s, props in self.labeling.items() if prop in props}
	
	@property
	def N_S(self) -> int:
		return len(self.states)
	
	@property
	def propositions(self) -> Set[str]:
		# 所有出现过的命题集
		props = set()
		for pset in self.labeling.values():
			props.update(pset)
		return props
	
	def to_dict(self) -> Dict[str, Any]:
		return {
			"states": list(self.states),
			"initials": list(self.initials),
			"transitions": [(s, d) for s, ds in self.transitions.items() for d in ds],
			"labeling": {s: list(ps) for s, ps in self.labeling.items()}
		}
	
	@classmethod
	def from_dict(cls, data: Dict[str, Any]) -> 'KripkeStructure':
		states = data.get("states", [])
		initials = data.get("initials", [])
		transitions = data.get("transitions", [])
		labeling = {s: set(ps) for s, ps in data.get("labeling", {}).items()}
		return cls(states=states, initials=initials, transitions=transitions, labeling=labeling)
	
	def __repr__(self) -> str:
		return f"KripkeStructure(states={len(self.states)}, initials={len(self.initials)}, transitions={sum(len(v) for v in self.transitions.values())}, props={len(self.propositions)})"
	
	# 可选：简单的可视化文本输出
	def pretty(self) -> str:
		lines = []
		lines.append(f"States: {sorted(self.states)}")
		lines.append(f"Initials: {sorted(self.initials)}")
		lines.append("Transitions:")
		for s in sorted(self.transitions):
			for d in sorted(self.transitions[s]):
				lines.append(f"  {s} -> {d}")
		lines.append("Labeling:")
		for s in sorted(self.labeling):
			lines.append(f"  {s}: {sorted(self.labeling[s])}")
		return "\n".join(lines)

	def encode(
		self,
		propositions: Optional[Iterable[str]] = None,
		states_order: Optional[Iterable[Any]] = None,
		device: Optional[torch.device] = None,
		dtype: Optional[torch.dtype] = torch.int8
	) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		"""
		将 Kripke 结构编码为 PyTorch tensors（按 main.tex 的定义）
		返回：
			s0: Tensor of shape (N_S,)  - 初始状态二进制向量
			R:  Tensor of shape (N_S, N_S) - 转移关系邻接矩阵
			L:  Tensor of shape (N_S, N_P) - 状态-命题标记矩阵
		参数：
			propositions: 指定命题列顺序（如果为 None，则使用结构中所有命题 + 'true' 的排序）
			states_order: 指定状态顺序（如果为 None，则按可排序方式排序，否则按 set 顺序）
			device: 返回 tensors 的 device（默认 None，即 CPU）
			dtype: 返回 tensors 的数据类型（默认 torch.int8）
		"""
		# 决定状态顺序
		if states_order is not None:
			states_list = list(states_order)
		else:
			try:
				states_list = sorted(self.states)
			except TypeError:
				states_list = list(self.states)

		# 决定命题顺序并包含 'true'
		if propositions is not None:
			props_list = list(propositions)
		else:
			props_set = set(self.propositions)
			props_set.add("true")
			try:
				props_list = sorted(props_set)
			except TypeError:
				props_list = list(props_set)

		N_S = len(states_list)
		N_P = len(props_list)

		# 索引映射
		state_to_idx = {s: i for i, s in enumerate(states_list)}
		prop_to_idx = {p: i for i, p in enumerate(props_list)}

		# 初始化 tensors
		s0 = torch.zeros((N_S,), dtype=dtype, device=device)
		R = torch.zeros((N_S, N_S), dtype=dtype, device=device)
		L = torch.zeros((N_S, N_P), dtype=dtype, device=device)

		# 填充 s0
		for s in self.initials:
			if s in state_to_idx:
				s0[state_to_idx[s]] = 1

		# 填充 R（邻接矩阵）
		for src, dsts in self.transitions.items():
			if src not in state_to_idx:
				continue
			i = state_to_idx[src]
			for dst in dsts:
				if dst in state_to_idx:
					j = state_to_idx[dst]
					R[i, j] = 1

		# 填充 L（标签矩阵）
		for s, props in self.labeling.items():
			if s not in state_to_idx:
				continue
			i = state_to_idx[s]
			for p in props:
				if p in prop_to_idx:
					j = prop_to_idx[p]
					L[i, j] = 1
		# 始终确保 'true' 列为 1
		if "true" in prop_to_idx:
			true_idx = prop_to_idx["true"]
			L[:, true_idx] = 1

		return s0, R, L

# 简单示例 / 测试
if __name__ == "__main__":
	ks = KripkeStructure()
	ks.add_state(0)
	ks.add_state(1)
	ks.add_state(2)
	ks.add_initial(0)
	ks.add_transition(0, 1)
	ks.add_transition(1, 2)
	ks.add_transition(2, 0)
	ks.set_label(0, {"p"})
	ks.set_label(1, {"q"})
	ks.add_label(2, "p")
	print("Kripke structure:")
	print(ks.pretty())
	print("Successors(1):", ks.successors(1))
	print("Predecessors(0):", ks.predecessors(0))
	print("States with p:", ks.labeled_states("p"))

	# 编码示例
	s0, R, L = ks.encode()
	print("\nEncoded Kripke structure:")
	print("s0:", s0)
	print("R:", R)
	print("L:", L)
