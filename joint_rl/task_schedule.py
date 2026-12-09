"""Resolve reset seeds from fixed training task schedules."""
from copy import deepcopy


def resolve_job(job, *, step, validating):
    job = deepcopy(job)
    tasks = job.pop('task_schedule', None)
    if tasks is not None:
        index = max(0, step - 1)
        if validating or not 0 <= index < len(tasks):
            raise ValueError('Invalid training task schedule index')
        job.update(tasks[index])
    games = job.pop('game_file_schedule', None)
    game_interval = job.pop('game_file_interval', 1)
    if games is not None:
        if type(game_interval) is not int or game_interval <= 0:
            raise ValueError('Invalid game schedule interval')
        index = (
            0 if step <= 0 else step // game_interval
        ) if validating else max(0, step - 1)
        if not 0 <= index < len(games):
            raise ValueError('Game schedule exhausted')
        job['game_file'] = games[index]
    schedule = job.pop('reset_seed_schedule', None)
    interval = job.pop('reset_seed_interval', 1)
    if schedule is None:
        return job
    if type(interval) is not int or interval <= 0:
        raise ValueError('Invalid reset-seed interval')
    index = (
        0 if step <= 0 else step // interval
    ) if validating else max(0, step - 1)
    if not 0 <= index < len(schedule):
        raise ValueError('Reset-seed schedule exhausted')
    seed = schedule[index]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid reset seed')
    job['reset_seed'] = seed
    return job
