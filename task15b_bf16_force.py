"""Task 15b: a laptop test aid for the bfloat16 path of WiFo-2. It is imported only when the laptop dry run sets TASK15_FORCE_BF16 (the notebook
ignores that variable on Kaggle) and by task15b_official_bf16.py and task15b_bf16_test.py. Needs torch only.

Why it exists. The Kaggle TINY run (Tesla T4, torch 2.11.0+cu130) stopped with `TypeError: Got unsupported ScalarType BFloat16` in
`y.cpu().numpy()`, where y came out of `torch.einsum(...)` applied to a float32 tensor inside `torch.amp.autocast("cuda", dtype=torch.bfloat16)`
(the traceback shows that y was bfloat16 there; the 15b notebook now prints the dtype in its autocast probe: einsum_of_float32_inside_autocast).
On the laptop (torch 2.15.0+cpu) `torch.autocast("cpu", dtype=torch.bfloat16)` leaves the float32 output of einsum float32, so CPU autocast alone does
not reproduce the failure. Level 2 adds the behaviour seen on CUDA: inside a CPU autocast region every `torch.einsum` gets its float32 inputs cast to
bfloat16 and returns bfloat16. The released WiFo-2 code calls einsum in `patchify` (the target of its NMSE) and in `PatchEmbed`, so level 2 also gives
the released arithmetic the dtypes it has on CUDA.

  level 1: torch.autocast("cpu", dtype=torch.bfloat16) (+ a shim for `1j * bfloat16`, see _mode)
  level 2: level 1 + einsum lowered to bfloat16 inside the autocast region (the dtype flow seen on CUDA)
"""
import contextlib


def _mode(level):
    import torch
    from torch.overrides import TorchFunctionMode

    def autocast_on():
        try:
            return torch.is_autocast_enabled("cpu")
        except TypeError:                                    # older torch
            return torch.is_autocast_cpu_enabled()

    def lower(a):                                              # float32 tensors (alone or in a list of operands) -> bfloat16
        if torch.is_tensor(a):
            return a.to(torch.bfloat16) if a.dtype == torch.float32 else a
        if isinstance(a, (list, tuple)):
            return type(a)(lower(b) for b in a)
        return a

    def widen(a):                                              # bfloat16 tensors -> float32
        return a.to(torch.float32) if torch.is_tensor(a) and a.dtype == torch.bfloat16 else a

    class CudaLikeDtypes(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if autocast_on():
                if level >= 2 and func is torch.einsum:
                    args = tuple(lower(a) for a in args)
                elif any(isinstance(a, complex) for a in args) and any(torch.is_tensor(a) and a.dtype == torch.bfloat16 for a in args):
                    # `1j * bfloat16_tensor` (WiFo2.forward, model.py line 1307): torch 2.15 on the CPU promotes this to BComplex32, which has no mul kernel
                    # ("mul_cpu" not implemented for 'BComplex32'); the Kaggle build (torch 2.11) ran the released command through this line. The
                    # tensor is widened to float32 first (result complex64); the value is only used for a quantity that our NMSE does not read.
                    args = tuple(widen(a) for a in args)
            return func(*args, **kwargs)

    return CudaLikeDtypes()


@contextlib.contextmanager
def forced_bf16(level=2):
    """CPU autocast to bfloat16 (level 1), with einsum lowered as CUDA autocast does it (level 2). Both levels widen `1j * bfloat16` (see _mode)."""
    import torch
    if int(level) < 1:
        yield
        return
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with _mode(int(level)):
            yield
