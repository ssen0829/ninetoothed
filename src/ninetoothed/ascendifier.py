import ast
import importlib.util


def _is_index_name(node):
    return isinstance(node, ast.Name) and node.id == "index"


def _is_positive_block(node):
    if isinstance(node, ast.Name) and "BLOCK_SIZE" in node.id:
        return True
    return isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value > 0


def _is_zero(node):
    return isinstance(node, ast.Constant) and node.value == 0


def _is_one(node):
    return isinstance(node, ast.Constant) and node.value == 1


def _same_ast(a, b):
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


class _Flat1DSimplifier(ast.NodeTransformer):
    """Algebraic simplification for flat 1D masked kernels where index >= 0."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        # (index // B) * B + (index % B)  ->  index
        if isinstance(node.op, ast.Add):
            left, right = node.left, node.right
            if (
                isinstance(left, ast.BinOp)
                and isinstance(left.op, ast.Mult)
                and isinstance(left.left, ast.BinOp)
                and isinstance(left.left.op, ast.FloorDiv)
                and _is_index_name(left.left.left)
                and _is_positive_block(left.left.right)
                and _same_ast(left.left.right, left.right)
                and isinstance(right, ast.BinOp)
                and isinstance(right.op, ast.Mod)
                and _is_index_name(right.left)
                and _same_ast(left.left.right, right.right)
            ):
                return ast.Name(id="index", ctx=ast.Load())
        # expr * 1 -> expr
        if isinstance(node.op, ast.Mult) and _is_one(node.right):
            return node.left
        # Flatten and simplify BitAnd mask chains
        if isinstance(node.op, ast.BitAnd):
            terms = []

            def collect(n):
                if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitAnd):
                    collect(n.left)
                    collect(n.right)
                else:
                    terms.append(n)

            collect(node)
            # First pass: drop tautologies and deduplicate
            seen = set()
            filtered = []
            index_lt_sizes = set()
            for t in terms:
                if self._is_tautology(t):
                    continue
                key = ast.unparse(t)
                if key in seen:
                    continue
                seen.add(key)
                filtered.append(t)
                if (
                    isinstance(t, ast.Compare)
                    and len(t.ops) == 1
                    and isinstance(t.ops[0], ast.Lt)
                    and _is_index_name(t.left)
                    and isinstance(t.comparators[0], ast.Name)
                ):
                    index_lt_sizes.add(t.comparators[0].id)

            # Second pass: drop (index // B < ceil(size / B)) when (index < size) exists
            if index_lt_sizes:
                final = []
                for t in filtered:
                    if self._is_redundant_block_bound(t, index_lt_sizes):
                        continue
                    final.append(t)
                filtered = final

            if not filtered:
                return ast.Constant(value=True)
            res = filtered[0]
            for t in filtered[1:]:
                res = ast.BinOp(left=res, op=ast.BitAnd(), right=t)
            return res
        return node

    @staticmethod
    def _is_tautology(node):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return False
        op = node.ops[0]
        left = node.left
        right = node.comparators[0]
        # index >= 0
        if isinstance(op, ast.GtE) and _is_index_name(left) and _is_zero(right):
            return True
        # (index // B) >= 0  or  (index % B) >= 0
        if (
            isinstance(op, ast.GtE)
            and _is_zero(right)
            and isinstance(left, ast.BinOp)
            and isinstance(left.op, (ast.FloorDiv, ast.Mod))
            and _is_index_name(left.left)
            and _is_positive_block(left.right)
        ):
            return True
        # (index % B) < B
        if (
            isinstance(op, ast.Lt)
            and isinstance(left, ast.BinOp)
            and isinstance(left.op, ast.Mod)
            and _is_index_name(left.left)
            and _is_positive_block(left.right)
            and _same_ast(left.right, right)
        ):
            return True
        return False

    @staticmethod
    def _is_redundant_block_bound(node, index_lt_sizes):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return False
        if not isinstance(node.ops[0], ast.Lt):
            return False
        left = node.left
        if not (
            isinstance(left, ast.BinOp)
            and isinstance(left.op, ast.FloorDiv)
            and _is_index_name(left.left)
            and _is_positive_block(left.right)
        ):
            return False
        rhs_text = ast.unparse(node.comparators[0])
        return any(size_name in rhs_text for size_name in index_lt_sizes)


def _is_tl_load_call(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in ("tl", "triton")
    )


def _has_tl_store(node):
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "store"
        ):
            return True
    return False


def _cse_loads_in_block(stmts):
    """Hoist duplicate tl.load(...) calls within a straight-line basic block."""
    # Split into segments separated by statements containing tl.store or control flow
    new_stmts = []
    seg = []

    def flush_seg(segment):
        if not segment:
            return []
        counts = {}
        first_idx = {}
        sample_node = {}
        for idx, st in enumerate(segment):
            for sub in ast.walk(st):
                if _is_tl_load_call(sub):
                    key = ast.unparse(sub)
                    counts[key] = counts.get(key, 0) + 1
                    if key not in first_idx:
                        first_idx[key] = idx
                        sample_node[key] = sub
        hoist_keys = [k for k, c in counts.items() if c >= 2]
        if not hoist_keys:
            return segment
        key_to_var = {k: f"_nt_ld_{i}" for i, k in enumerate(hoist_keys)}
        insert_before = {}
        for k in hoist_keys:
            insert_before.setdefault(first_idx[k], []).append(k)

        class _Replacer(ast.NodeTransformer):
            def visit_Call(self, node):
                if _is_tl_load_call(node):
                    key = ast.unparse(node)
                    if key in key_to_var:
                        return ast.Name(id=key_to_var[key], ctx=ast.Load())
                return self.generic_visit(node)

        out = []
        replacer = _Replacer()
        for idx, st in enumerate(segment):
            for k in insert_before.get(idx, ()):
                out.append(
                    ast.Assign(
                        targets=[ast.Name(id=key_to_var[k], ctx=ast.Store())],
                        value=ast.parse(k, mode="eval").body,
                    )
                )
            out.append(replacer.visit(st))
        return out

    for st in stmts:
        if isinstance(st, ast.If):
            new_stmts.extend(flush_seg(seg))
            seg = []
            st.body = _cse_loads_in_block(st.body)
            st.orelse = _cse_loads_in_block(st.orelse)
            new_stmts.append(st)
        elif isinstance(st, (ast.For, ast.While)) or _has_tl_store(st):
            new_stmts.extend(flush_seg(seg))
            seg = []
            new_stmts.append(st)
        else:
            seg.append(st)
    new_stmts.extend(flush_seg(seg))
    return new_stmts


class Ascendifier(ast.NodeTransformer):
    def __init__(self):
        super().__init__()
        self.max_axes = None

        try:
            from triton.backends.ascend.runtime.utils import valid_axis_names

            self.max_axes = len(valid_axis_names)
        except ImportError:
            pass

    def transform(self, source: str) -> str:
        tree = self.visit(ast.parse(source))
        # Flat masked kernels tolerate extra logical programs. Align their
        # grid to physical vector cores to avoid duplicate first-tile work
        # in the installed Ascend auto-blockify loop's partial final wave.
        flat_masked = ("offsets = tl.program_id(0) * BLOCK" in source
                       and "mask = offsets <" in source
                       and "tl.sum(" not in source and "tl.dot(" not in source)
        if flat_masked:
            tree = _Flat1DSimplifier().visit(tree)
            import copy
            for node in tree.body:
                if (
                    isinstance(node, ast.FunctionDef)
                    and node.name.endswith("_kernel")
                    and not any(isinstance(st, ast.If) for st in node.body)
                ):
                    stride_args = [
                        a.arg for a in node.args.args if a.arg.endswith("_stride_0")
                    ]
                    has_higher = any(
                        a.arg.endswith("_stride_1") for a in node.args.args
                    )
                    if stride_args and not has_higher and len(node.body) > 3:
                        # Specialize contiguous stride_0 == 1 fast path for 1D kernels
                        # (e.g. kernels with Tensor(0) scalars that skipped emitter specialization).
                        stride_set = set(stride_args)
                        prefix = node.body[:3]
                        tail = node.body[3:]

                        class _UnitStride(ast.NodeTransformer):
                            def visit_BinOp(self, n):
                                n = self.generic_visit(n)
                                if (
                                    isinstance(n.op, ast.Mult)
                                    and isinstance(n.right, ast.Name)
                                    and n.right.id in stride_set
                                ):
                                    return n.left
                                return n

                        fast_tail = [_UnitStride().visit(copy.deepcopy(st)) for st in tail]
                        cond = ast.parse(
                            " and ".join(f"{s} == 1" for s in stride_args),
                            mode="eval",
                        ).body
                        node.body = prefix + [ast.If(test=cond, body=fast_tail, orelse=tail)]
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_kernel"):
                node.body = _cse_loads_in_block(node.body)
        for node in ast.walk(tree):
            if (flat_masked and isinstance(node, ast.FunctionDef)
                    and node.name.startswith("launch_")):
                # Use a larger vector block on large 1D tensors for full Ascend HBM bandwidth.
                size_param = next(
                    (a.arg for a in node.args.args if "_size_0" in a.arg), None
                )
                ptr_param = node.args.args[0].arg if node.args.args else None
                has_only_1d = size_param is not None and not any(
                    "_size_1" in a.arg for a in node.args.args
                )
                is_simple_ew = (
                    "tl.exp(" not in source
                    and "tl.tanh(" not in source
                    and "tl.sin(" not in source
                    and "tl.cos(" not in source
                    and "tl.log(" not in source
                    and "tl.erf(" not in source
                    and "tl.sigmoid(" not in source
                    and "tl.rsqrt(" not in source
                    and "tl.sqrt(" not in source
                    and "tl.cast(" not in source
                    and "tl.floor(" not in source
                    and "tl.ceil(" not in source
                    and "tl.rand(" not in source
                    and "tl.randint(" not in source
                    and "libdevice." not in source
                )
                is_heavy_ub = (
                    "tl.rand(" in source
                    or "tl.randint(" in source
                    or "libdevice." in source
                )
                if has_only_1d:
                    for stmt in node.body:
                        if (
                            isinstance(stmt, ast.Assign)
                            and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)
                            and stmt.targets[0].id == "block"
                            and isinstance(stmt.value, ast.Constant)
                            and stmt.value.value == 512
                        ):
                            if is_simple_ew and ptr_param is not None:
                                expr = (
                                    f"16384 if ({size_param} >= 262144 and {ptr_param}.element_size() <= 2) "
                                    f"else (8192 if {size_param} >= 65536 else "
                                    f"(4096 if {size_param} >= 32768 else 512))"
                                )
                            elif is_heavy_ub:
                                expr = f"4096 if {size_param} >= 32768 else 512"
                            else:
                                expr = (
                                    f"8192 if {size_param} >= 65536 else "
                                    f"(4096 if {size_param} >= 32768 else 512)"
                                )
                            stmt.value = ast.parse(expr, mode="eval").body
            if (flat_masked and isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "grid"
                    and isinstance(node.value, ast.Tuple)
                    and len(node.value.elts) == 1):
                count = node.value.elts[0]
                node.value.elts[0] = ast.parse(
                    f"triton.cdiv({ast.unparse(count)}, _nt_vector_cores) * _nt_vector_cores", mode="eval"
                ).body
        if any(isinstance(n, ast.Name) and n.id in
               {'_nt_ascend_fmod', '_nt_ascend_copysign'} for n in ast.walk(tree)):
            from ninetoothed.ascend_math_source import FMOD_SOURCE
            position = next((i for i, n in enumerate(tree.body)
                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), len(tree.body))
            tree.body[position:position] = ast.parse(FMOD_SOURCE).body

        if flat_masked:
            tree.body[0:0] = ast.parse(
                "from triton.backends.ascend.runtime.utils import num_vector_core as _nt_vector_cores"
            ).body
        return ast.unparse(ast.fix_missing_locations(tree)) + "\n"

    @staticmethod
    def _is_triton_language_name(node):
        return isinstance(node, ast.Name) and node.id in ("triton.language", "tl")

    @staticmethod
    def _is_triton_language(node):
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "language"
            and isinstance(node.value, ast.Name)
            and node.value.id == "triton"
        )

    @classmethod
    def _is_triton_language_member(cls, node, member):
        return (
            isinstance(node, ast.Attribute)
            and node.attr == member
            and (
                cls._is_triton_language_name(node.value)
                or cls._is_triton_language(node.value)
            )
        )

    @staticmethod
    def _clone(node):
        return ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval").body)

    @classmethod
    def _make_member_call(cls, namespace, member, *args):
        return ast.Call(
            func=ast.Attribute(value=cls._clone(namespace), attr=member),
            args=[cls._clone(arg) for arg in args],
            keywords=[],
        )

    @staticmethod
    def _triton_language_namespace():
        return ast.Attribute(value=ast.Name(id="triton"), attr="language")

    @staticmethod
    def _is_triton_autotune_call(node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "triton"
            and node.func.attr == "autotune"
        )

    @staticmethod
    def _is_sequence_literal(node):
        return isinstance(node, (ast.List, ast.Tuple))

    @staticmethod
    def _autotune_key_priority(item):
        index, key_node = item
        value = str(key_node.value)

        if "next_power_of_2" in value:
            priority = 2
        elif "constexpr" in value:
            priority = 1
        else:
            priority = 0

        return priority, index

    @classmethod
    def _filter_autotune_keys(cls, key_nodes, max_axes):
        size_keys = [
            key_node
            for key_node in key_nodes
            if isinstance(key_node, ast.Constant) and "size" in str(key_node.value)
        ]

        return [
            key_node
            for _, key_node in sorted(
                enumerate(size_keys), key=cls._autotune_key_priority
            )
        ][:max_axes]

    @classmethod
    def _rewrite_autotune_keyword(cls, keyword, max_axes):
        if keyword.arg == "key" and cls._is_sequence_literal(keyword.value):
            keyword.value.elts = cls._filter_autotune_keys(keyword.value.elts, max_axes)

    @classmethod
    def _rewrite_autotune_call(cls, node, max_axes):
        for keyword in node.keywords:
            cls._rewrite_autotune_keyword(keyword, max_axes)

        return

    @classmethod
    def _rewrite_load_call(cls, node):
        if not cls._is_triton_language_member(node.func, "load"):
            return

        for keyword in node.keywords:
            if (
                keyword.arg == "other"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is None
            ):
                keyword.value.value = 0.0

    @classmethod
    def _rewrite_clamp_call(cls, node):
        if not cls._is_triton_language_member(node.func, "clamp"):
            return node

        if len(node.args) < 3 or node.keywords:
            return node

        maximum = cls._make_member_call(
            node.func.value, "maximum", node.args[0], node.args[1]
        )

        return cls._make_member_call(node.func.value, "minimum", maximum, node.args[2])

    def visit_Attribute(self, node):
        self.generic_visit(node)

        if type(self)._is_triton_language_member(node, "float64"):
            node.attr = "float32"

        return node

    def visit_ImportFrom(self, node):
        self.generic_visit(node)

        if node.module == "triton.language.extra":
            for alias in node.names:
                if alias.name == "libdevice":
                    # Triton-Ascend releases have used both namespaces.  The
                    # current environment ships the CANN namespace, while
                    # newer packages may expose ``extra.ascend``.
                    node.module = (
                        "triton.language.extra.ascend"
                        if importlib.util.find_spec("triton.language.extra.ascend")
                        else "triton.language.extra.cann"
                    )

        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'libdevice'
                and node.func.attr in {'fmod', 'copysign'}):
            node.func = ast.Name(id='_nt_ascend_' + node.func.attr, ctx=ast.Load())

        if type(self)._is_triton_autotune_call(node):
            type(self)._rewrite_autotune_call(node, self.max_axes)

        type(self)._rewrite_load_call(node)

        return type(self)._rewrite_clamp_call(node)
