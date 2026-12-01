"""Lifecycle for the reviewed-story runtime's dedicated workers."""


def initialize_reviewed_model_worker():
    # MLX compilation caches can retain Python objects in thread-local state.
    # Disable compilation before this worker first loads or runs a model.
    import mlx.core as mx
    mx.disable_compile()


def shutdown_reviewed_workers(workers):
    for worker in workers:
        worker.shutdown(wait=True)
