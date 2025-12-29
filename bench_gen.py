
import asyncio
import time

async def source():
    for i in range(10000):
        yield b"token"

async def wrapper(func):
    async for item in func():
        yield item

async def run_direct():
    start = time.time()
    async for item in source():
        pass
    return time.time() - start

async def run_wrapped():
    start = time.time()
    async for item in wrapper(source):
        pass
    return time.time() - start

async def main():
    t_direct = await run_direct()
    t_wrapped = await run_wrapped()
    print(f"Direct: {t_direct:.5f}s")
    print(f"Wrapped: {t_wrapped:.5f}s")
    print(f"Overhead per token: {(t_wrapped - t_direct) / 10000 * 1000:.5f} ms")

asyncio.run(main())
