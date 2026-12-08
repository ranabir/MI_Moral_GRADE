# Failure Log

## 26_msgs — 2026-05-31T18:12:19.945612+00:00

**Error:** RuntimeError: MPS backend out of memory (MPS allocated: 13.89 GiB, other allocations: 15.70 GiB, max allowed: 30.19 GiB). Tried to allocate 890.25 MiB on private pool. Use PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 to disable upper limit for memory allocations (may cause system failure).

**Model:** qwen2_5_1_5b_instruct

```
Traceback (most recent call last):
  File "/Users/rono/Projects/MI-Moral-GRADE/scripts/26_compute_msgs.py", line 158, in main
    m = compute_msgs_single(
        ^^^^^^^^^^^^^^^^^^^^
  File "/Users/rono/Projects/MI-Moral-GRADE/src/moral_strain/gradients/msgs.py", line 125, in compute_msgs_single
    nll.backward(retain_graph=False)
  File "/Library/Frameworks/Python.framework/Versions/3.11/lib/python3.11/site-packages/torch/_tensor.py", line 625, in backward
    torch.autograd.backward(
  File "/Library/Frameworks/Python.framework/Versions/3.11/lib/python3.11/site-packages/torch/autograd/__init__.py", line 354, in backward
    _engine_run_backward(
  File "/Library/Frameworks/Python.framework/Versions/3.11/lib/python3.11/site-packages/torch/autograd/graph.py", line 841, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: MPS backend out of memory (MPS allocated: 13.89 GiB, other allocations: 15.70 GiB, max allowed: 30.19 GiB). Tried to allocate 890.25 MiB on private pool. Use PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 to disable upper limit for memory allocations (may cause system failure).

```

---
