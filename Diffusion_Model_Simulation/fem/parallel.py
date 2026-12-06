"""Process-pool helper shared by the element-level parallel routines."""


def parallel_map(worker, tasks, workers, executor=None):
    """Apply a worker to each task and collect results in input order.

    Parameters
    ----------
    worker : callable
        Function accepting one task as its sole argument. For a process
        pool, the worker, task arguments, and results must be picklable,
        so it has to be a module-level function.
    tasks : sequence
        Inputs to ``worker``. Parallel execution needs ``len(tasks)`` to
        compute the chunk size; serial execution needs only an iterable.
    workers : int
        Expected number of workers (at least 1). A value of 1 forces serial
        execution. Otherwise it sets the chunk size, not the number of
        processes in the supplied executor.
    executor : concurrent.futures.Executor or None
        Existing executor to run the tasks on. If None, run serially
        regardless of ``workers``. This function neither creates nor shuts
        down an executor.

    Returns
    -------
    list
        One worker result per task, in the order the tasks were supplied.

    Raises
    ------
    TypeError
        If the tasks are not iterable, lack a length in parallel mode, or
        the worker cannot be called with a task.
    ZeroDivisionError
        If ``workers`` is zero and an executor is supplied.
    RuntimeError
        If the executor cannot accept work, for example after shutdown or
        when its process pool is broken.

    Examples
    --------
    >>> parallel_map(abs, [-3, 1, -2], workers=1)
    [3, 1, 2]
    """
    if workers == 1 or executor is None:
        return list(map(worker, tasks))
    # chunksize reduces scheduling overhead for large meshes.
    chunksize = max(1, len(tasks) // (workers * 4))
    return list(executor.map(worker, tasks, chunksize=chunksize))
