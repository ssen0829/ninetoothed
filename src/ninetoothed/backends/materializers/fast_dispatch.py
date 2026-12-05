"""General validated fast-path dispatch for single-kernel Ascend Triton Handles."""

import os


class _RecordingProxy:
    """Intercepts a single JITFunction[grid](*args, **kwargs) call during cold launch."""

    __slots__ = ("kernel", "calls")

    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = []

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
            return self.kernel[grid](*args, **kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self.kernel, name)


class AscendFastLaunch:
    """Reuse Triton's CompiledKernel runner directly on repeated shapes/dtypes.

    Bypasses _verified_runtime_launch (which misses whenever an output tensor is
    freshly allocated) and Triton's Python JITFunction binder, while preserving
    the exact tensor/scalar/alignment/stream/globals contracts and never
    retaining tensor references.
    """

    def __init__(self, wrapped, module, kernel_attr, kernel, compilation):
        import torch
        import torch_npu
        from triton.compiler.compiler import CompiledKernel

        self.wrapped = wrapped
        self.module = module
        self.kernel_attr = kernel_attr
        self.kernel = kernel
        self.plans = {}
        self._CompiledKernel = CompiledKernel

        abi = compilation.launch_abi
        self.public_args = abi.public_args
        self.num_public_args = len(abi.public_args)
        specs = {spec.name: spec for spec in compilation.kernel.tensors}
        self.tensor_indices = tuple(
            i
            for i, name in enumerate(abi.public_args)
            if specs[name].attrs.get("source_ndim", specs[name].ndim) > 0
        )
        self.scalar_indices = tuple(
            i for i in range(self.num_public_args) if i not in self.tensor_indices
        )
        constexpr_sources = {
            b.source
            for b in abi.kernel_args
            if b.kind in {"constexpr", "meta"}
        }
        self.constexpr_scalar_indices = tuple(
            i for i in self.scalar_indices if abi.public_args[i] in constexpr_sources
        )
        self.dynamic_scalar_indices = tuple(
            i for i in self.scalar_indices if i not in self.constexpr_scalar_indices
        )
        self.output_index = (
            abi.public_args.index(abi.outputs[0]) if abi.outputs else None
        )
        self.eligible = (
            kernel is not None
            and self.output_index is not None
            and len(self.tensor_indices) > 0
            and hasattr(kernel, "cache")
            and hasattr(kernel, "binder")
            and hasattr(kernel, "used_global_vals")
        )
        self.current_device = torch.npu.current_device
        self.device_context = torch.npu.device
        self.current_stream = getattr(
            torch_npu._C,
            "_npu_getCurrentRawStreamNoWait",
            torch_npu._C._npu_getCurrentRawStream,
        )
        self._is_two_tensor_only = (
            len(self.tensor_indices) == 2
            and not self.scalar_indices
            and self.tensor_indices == (0, 1)
        )
        self._is_three_tensor_only = (
            len(self.tensor_indices) == 3
            and not self.scalar_indices
            and self.tensor_indices == (0, 1, 2)
        )

    def __call__(self, *args, **kwargs):
        if not self.eligible or self.kernel.pre_run_hooks:
            return self.wrapped(*args, **kwargs)

        extra_kwargs_key = ()
        if kwargs:
            if len(args) == self.num_public_args:
                call_args = args
                try:
                    extra_kwargs_key = tuple(
                        sorted((k, type(v), v) for k, v in kwargs.items())
                    )
                except TypeError:
                    return self.wrapped(*args, **kwargs)
            elif len(args) + len(kwargs) == self.num_public_args:
                try:
                    call_args = args + tuple(
                        kwargs[name] for name in self.public_args[len(args) :]
                    )
                except KeyError:
                    return self.wrapped(*args, **kwargs)
            else:
                return self.wrapped(*args, **kwargs)
        else:
            if len(args) != self.num_public_args:
                return self.wrapped(*args, **kwargs)
            call_args = args

        used_globals = self.kernel.used_global_vals
        if used_globals:
            missing = object()
            for (name, _), (value, namespace) in used_globals.items():
                if namespace.get(name, missing) != value:
                    return self.wrapped(*args, **kwargs)

        device = self.current_device()
        debug = os.environ.get("TRITON_DEBUG") == "1"

        if self._is_two_tensor_only:
            t0, t1 = call_args
            if (
                not hasattr(t0, "data_ptr")
                or not hasattr(t1, "data_ptr")
                or t0.device.type != "npu"
                or t1.device.type != "npu"
                or 0 in t0.shape
                or 0 in t1.shape
            ):
                return self.wrapped(*args, **kwargs)
            first_index = t0.device.index
            if first_index is not None and first_index != device:
                with self.device_context(t0.device):
                    return self(*args, **kwargs)
            tensors = call_args
            key = (
                device,
                debug,
                extra_kwargs_key,
                t0.shape,
                t0.stride(),
                t0.dtype,
                t0.data_ptr() & 15,
                t1.shape,
                t1.stride(),
                t1.dtype,
                t1.data_ptr() & 15,
            )
        elif self._is_three_tensor_only:
            t0, t1, t2 = call_args
            if (
                not hasattr(t0, "data_ptr")
                or not hasattr(t1, "data_ptr")
                or not hasattr(t2, "data_ptr")
                or t0.device.type != "npu"
                or t1.device.type != "npu"
                or t2.device.type != "npu"
                or 0 in t0.shape
                or 0 in t1.shape
                or 0 in t2.shape
            ):
                return self.wrapped(*args, **kwargs)
            first_index = t0.device.index
            if first_index is not None and first_index != device:
                with self.device_context(t0.device):
                    return self(*args, **kwargs)
            tensors = call_args
            key = (
                device,
                debug,
                extra_kwargs_key,
                t0.shape,
                t0.stride(),
                t0.dtype,
                t0.data_ptr() & 15,
                t1.shape,
                t1.stride(),
                t1.dtype,
                t1.data_ptr() & 15,
                t2.shape,
                t2.stride(),
                t2.dtype,
                t2.data_ptr() & 15,
            )
        else:
            tensors = tuple(call_args[i] for i in self.tensor_indices)
            for t in tensors:
                if not hasattr(t, "data_ptr") or t.device.type != "npu" or 0 in t.shape:
                    return self.wrapped(*args, **kwargs)
            first_index = tensors[0].device.index
            if first_index is not None and first_index != device:
                with self.device_context(tensors[0].device):
                    return self(*args, **kwargs)
            try:
                dyn_scalar_key = tuple(
                    (
                        type(call_args[i]),
                        call_args[i] == 1,
                        (call_args[i] & 15) == 0,
                    )
                    if type(call_args[i]) is int
                    else type(call_args[i])
                    if type(call_args[i]) is float
                    else (type(call_args[i]), call_args[i])
                    for i in self.dynamic_scalar_indices
                )
                key = (
                    device,
                    debug,
                    extra_kwargs_key,
                    tuple(
                        (
                            t.shape,
                            t.stride(),
                            t.dtype,
                            t.device.index,
                            t.data_ptr() & 15,
                        )
                        for t in tensors
                    ),
                    tuple(
                        (type(call_args[i]), call_args[i])
                        for i in self.constexpr_scalar_indices
                    ),
                    dyn_scalar_key,
                )
            except TypeError:
                return self.wrapped(*args, **kwargs)

        plan = self.plans.get(key)
        if plan is not None:
            run_fn, g0, g1, g2, fn_handle, packed_meta, compiled, entries = plan
            dynamic = [
                tensors[v] if kind == 1 else call_args[v] if kind == 2 else v
                for kind, v in entries
            ]
            stream = self.current_stream(device)
            CK = self._CompiledKernel
            enter_hook = CK.launch_enter_hook
            exit_hook = CK.launch_exit_hook
            if enter_hook is None and exit_hook is None:
                run_fn(g0, g1, g2, stream, fn_handle, packed_meta, None, None, None, *dynamic)
            else:
                launch_meta = compiled.launch_metadata((g0, g1, g2), stream, *dynamic)
                run_fn(
                    g0,
                    g1,
                    g2,
                    stream,
                    fn_handle,
                    packed_meta,
                    launch_meta,
                    enter_hook,
                    exit_hook,
                    *dynamic,
                )
            return call_args[self.output_index]

        # Cold path: intercept the underlying kernel launch once to build a plan.
        proxy = _RecordingProxy(self.kernel)
        orig_obj = self.module.__dict__.get(self.kernel_attr)
        self.module.__dict__[self.kernel_attr] = proxy
        try:
            result = self.wrapped(*args, **kwargs)
        finally:
            self.module.__dict__[self.kernel_attr] = orig_obj

        if len(proxy.calls) == 1:
            grid, kargs, kkwargs = proxy.calls[0]
            if (
                not callable(grid)
                and isinstance(grid, (tuple, list))
                and all(isinstance(g, int) for g in grid)
                and 1 <= len(grid) <= 3
                and self.kernel.binder is not None
            ):
                bind_kwargs = dict(kkwargs)
                bind_kwargs["debug"] = bind_kwargs.get("debug", False) or debug
                try:
                    _, signature, constants, dynamic, excess = self.kernel.binder(
                        *kargs, **bind_kwargs
                    )
                    cache_key = "".join(signature) + str((constants, excess))
                    compiled = self.kernel.cache[device].get(cache_key)
                except Exception:
                    compiled = None

                if compiled is not None and not hasattr(compiled, "result"):
                    tensor_ptrs = [t.data_ptr() for t in tensors]
                    dyn_scalars = [
                        (i, call_args[i]) for i in self.dynamic_scalar_indices
                    ]
                    entries = []
                    cacheable = True
                    for value in dynamic:
                        if hasattr(value, "data_ptr"):
                            idx = next(
                                (i for i, t in enumerate(tensors) if value is t),
                                None,
                            )
                            if idx is None:
                                vptr = value.data_ptr()
                                idx = next(
                                    (i for i, p in enumerate(tensor_ptrs) if p == vptr),
                                    None,
                                )
                            if idx is None:
                                cacheable = False
                                break
                            entries.append((1, idx))
                        elif isinstance(value, (int, float, bool, str, type(None))):
                            matched_s = next(
                                (
                                    i
                                    for i, sv in dyn_scalars
                                    if type(sv) is type(value) and sv == value
                                ),
                                None,
                            )
                            if matched_s is not None:
                                entries.append((2, matched_s))
                            else:
                                entries.append((0, value))
                        else:
                            cacheable = False
                            break

                    if cacheable:
                        compiled._init_handles()
                        padded = tuple(grid) + (1,) * (3 - len(grid))
                        if len(self.plans) >= 64:
                            self.plans.pop(next(iter(self.plans)))
                        self.plans[key] = (
                            compiled.run,
                            padded[0],
                            padded[1],
                            padded[2],
                            compiled.function,
                            compiled.packed_metadata,
                            compiled,
                            tuple(entries),
                        )

        return result
