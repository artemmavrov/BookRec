import asyncpg


async def create_pool(dsn: str, max_size: int = 5) -> asyncpg.Pool:
    return await asyncpg.create_pool(dsn, min_size=0, max_size=max_size)
