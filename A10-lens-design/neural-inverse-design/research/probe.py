"""Small synchronous CUDA smoke test. No CPU fallback."""
import os
os.environ.update(JAX_PLATFORMS="cuda", JAX_ENABLE_X64="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
import jax
import jax.numpy as jnp
x=jnp.arange(8,dtype=jnp.float64)
y=jax.jit(lambda z:z@z)(x).block_until_ready()
print(jax.__version__, y.device, y.dtype, float(y))
assert y.device.platform=="gpu" and y.dtype==jnp.float64 and float(y)==140
