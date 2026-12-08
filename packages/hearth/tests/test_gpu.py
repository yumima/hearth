"""The GPU scheduler, other GPU users, and the GPU mode (4.12)."""

import asyncio
import subprocess

import pytest

from hearth import gpu


def test_an_exclusive_lease_waits_for_chats_and_holds_new_ones_back():
    async def go():
        s, log = gpu.Scheduler(), []

        async def chat(name, secs):
            async with s.share():
                log.append(f"{name}+")
                await asyncio.sleep(secs)
                log.append(f"{name}-")

        async def image():
            async with s.own("image", timeout=2):
                log.append("img+")
                await asyncio.sleep(0.05)
                log.append("img-")

        a = asyncio.create_task(chat("a", 0.1))
        await asyncio.sleep(0.01)
        i = asyncio.create_task(image())
        await asyncio.sleep(0.01)
        b = asyncio.create_task(chat("b", 0.01))  # (after the image asked: waits for it)
        await asyncio.gather(a, i, b)
        return log
    assert asyncio.run(go()) == ["a+", "a-", "img+", "img-", "b+", "b-"]


def test_new_chats_wait_for_a_waiting_image_only_a_little(monkeypatch):
    monkeypatch.setattr(gpu, "SHARE_YIELD_S", 0.05)

    async def go():
        s = gpu.Scheduler()
        async def image():
            async with s.own("image", timeout=1):
                pass
        async with s.share():
            img = asyncio.create_task(image())
            await asyncio.sleep(0.01)
            async with s.share():  # (a new chat: held back briefly, then goes on)
                pass
            assert not img.done()
        img.cancel()
    asyncio.run(asyncio.wait_for(go(), 2))


def test_an_exclusive_lease_gives_up_and_lets_chats_go_on():
    async def go():
        s = gpu.Scheduler()
        async with s.share():
            with pytest.raises(gpu.Busy):
                async with s.own("image", timeout=0.05):
                    pass
            assert s.wanting == 0
        async with s.share():  # (nothing held back any more)
            return s.state()
    assert asyncio.run(go())["shared"] == 1


def test_other_gpu_users_are_found_and_hearths_own_left_out(monkeypatch):
    out = ("123, /usr/bin/ollama, 9000\n456, /usr/bin/blender, 3000\n789, [Not Found], 0\n"
           "321, Hearthstone.exe, 3000\n654, /opt/x/render, [N/A]\n")
    monkeypatch.setenv("HEARTH_COMFY_DIR", "/opt/ComfyUI")
    monkeypatch.setattr(gpu, "_cmdline", lambda pid: "python /opt/ComfyUI/main.py --listen" if pid == 789 else "")
    got = gpu.others(run=lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out))
    assert got == [{"pid": 456, "name": "blender", "mib": 3000}, {"pid": 321, "name": "Hearthstone.exe", "mib": 3000},
                   {"pid": 654, "name": "render", "mib": None}]
    assert gpu.heavy([got[2]]) and not gpu.heavy([{"pid": 1, "name": "x", "mib": 300}])

    def broken(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert gpu.others(run=broken) == []


def test_a_switched_off_gpu_is_told(tmp_path):
    (tmp_path / "dgpu_disable").write_text("1\n")
    (tmp_path / "gpu_mux_mode").write_text("1\n")
    m = gpu.mode(tmp_path)
    assert m["dgpu"] == "off" and m["mux"] == "hybrid" and "Integrated" in m["note"]
    (tmp_path / "dgpu_disable").write_text("0\n")
    assert "note" not in gpu.mode(tmp_path)
    assert gpu.mode(tmp_path / "none", tmp_path / "none") == {"dgpu": "unknown"}
    arm = tmp_path / "arm" / "dgpu_disable"
    arm.mkdir(parents=True)
    (arm / "current_value").write_text("1\n")
    assert gpu.mode(tmp_path / "none", tmp_path / "arm")["dgpu"] == "off"  # (asus-armoury, the newer kernels')
