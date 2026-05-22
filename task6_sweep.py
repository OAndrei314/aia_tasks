import torch
import triton
import triton.language as tl


DEVICE = torch.device("cuda")


def gflops(N, time_ms):
    return 2 * N**3 / (time_ms * 1e-3) / 1e9


def kernel_info(jit_fn):
    cache = None
    for attr in ("device_caches", "cache"):
        if hasattr(jit_fn, attr):
            cache = getattr(jit_fn, attr)
            break
    if not cache:
        return None

    def find_compiled(obj, depth=0):
        if depth > 8 or obj is None:
            return None
        if hasattr(obj, "metadata") and not isinstance(obj, (dict, list, tuple)):
            return obj
        if isinstance(obj, dict):
            for v in obj.values():
                r = find_compiled(v, depth + 1)
                if r is not None:
                    return r
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                r = find_compiled(v, depth + 1)
                if r is not None:
                    return r
        return None

    k = find_compiled(cache)
    if k is None:
        return None
    md = k.metadata
    return dict(
        n_regs=getattr(k, "n_regs", None),
        n_spills=getattr(k, "n_spills", None),
        shared_bytes=getattr(md, "shared", None),
        num_warps=getattr(md, "num_warps", None),
        num_stages=getattr(md, "num_stages", None),
    )


@triton.jit
def simple_tiled_matmul_kernel(a_ptr, b_ptr, c_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    offs = tl.arange(0, BLOCK)

    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k in range(0, N, BLOCK):
        offs_k = k + offs
        a = tl.load(
            a_ptr + offs_m[:, None] * N + offs_k[None, :],
            mask=(offs_m[:, None] < N) & (offs_k[None, :] < N),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * N + offs_n[None, :],
            mask=(offs_k[:, None] < N) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b)

    tl.store(
        c_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < N) & (offs_n[None, :] < N),
    )


def simple_tiled_matmul(a, b, BLOCK=64):
    N = a.shape[0]
    c = torch.empty((N, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(N, BLOCK), triton.cdiv(N, BLOCK))
    simple_tiled_matmul_kernel[grid](a, b, c, N, BLOCK=BLOCK, num_warps=4)
    return c


N = 2048
A = torch.rand((N, N), device=DEVICE, dtype=torch.float32) - 0.5
B = torch.rand((N, N), device=DEVICE, dtype=torch.float32) - 0.5

print("torch.matmul baseline")
t_torch = triton.testing.do_bench(lambda: torch.matmul(A, B), warmup=20, rep=100)
print(f"BLOCK=torch time_ms={t_torch:.4f} gflops={gflops(N, t_torch):.1f}")

for block in (8, 16, 32, 64, 128, 256, 512):
    try:
        C = simple_tiled_matmul(A, B, block)
        torch.cuda.synchronize()
        # Check a few smaller blocks for correctness cost-effectively.
        if block <= 128:
            torch.testing.assert_close(C, torch.matmul(A, B), atol=1e-1, rtol=1e-2)
        t = triton.testing.do_bench(lambda b=block: simple_tiled_matmul(A, B, b), warmup=20, rep=100)
        print(
            f"BLOCK={block} time_ms={t:.4f} gflops={gflops(N, t):.1f} "
            f"sram_bytes={2 * block * block * 4} info={kernel_info(simple_tiled_matmul_kernel)}"
        )
    except Exception as exc:
        print(f"BLOCK={block} FAILED: {type(exc).__name__}: {exc}")
