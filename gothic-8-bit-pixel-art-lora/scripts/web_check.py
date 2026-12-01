"""Exercise Dreambot web routes in-process with its real local MLX worker."""

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
from common import MODEL, ROOT, offline, snapshot, write
from review import sheet


async def run(mode):
    offline()
    from dreambot.config import Config, default_home
    from dreambot.core.service import Dreambot
    from dreambot.frontends.web.server import WebApp

    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    dest = ROOT / "evaluation" / "checkpoints" / "web"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        home = Path(tmp)
        if mode == "adapter":
            (home / "loras").symlink_to(default_home() / "loras", target_is_directory=True)
        cfg = Config(
            home=home,
            output_dir=Path(tmp) / "output",
            defaults={"enhance": False},
            models={MODEL: {"weights": str(snapshot())}},
        )
        async with Dreambot(cfg) as bot:
            web = WebApp(bot, hosts=frozenset({"localhost"}))
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=web.app),
                    base_url="http://localhost",
                    headers={"Origin": "http://localhost"},
                ) as client:
                    (await client.get("/")).raise_for_status()

                    async def post(route, **kw):
                        result = await client.post(route, **kw)
                        if not result.is_success:
                            raise RuntimeError(result.text)
                        return result.json()

                    cases = [("plain", "", [])]
                    if mode == "styles":
                        pictures = []
                        for name in ["p01", "p13", "p16"]:
                            path = ROOT / f"dataset/curated/{name}.png"
                            item = await post(
                                "/api/uploads", files={"file": (path.name, path.read_bytes(), "image/png")}
                            )
                            pictures.append({"upload": item["uploads"][0]["id"]})
                        book = (await post("/api/lookbooks", json={"name": "Moon and brass"}))["lookbook"]
                        book = (
                            await post(
                                "/api/lookbooks/" + book["id"] + "/images", json={"pictures": pictures}
                            )
                        )["lookbook"]
                        cases.extend(
                            [
                                ("reference", "--sref @1 --sv 3", pictures[:1]),
                                ("lookbook", "--p " + book["code"] + " --sv 3", []),
                            ]
                        )
                    else:
                        cases = [("adapter", "--lora gothic-8-bit-pixel-art:0.75", [])]
                    items = []
                    for label, flags, attached in cases:
                        prompt = (
                            "gothic8plus, a lantern bearer under a stone arch, side-view gothic pixel art "
                            f"--model {MODEL} --seed 4291 --n 1 {flags}"
                        )
                        if label == "adapter":
                            from PIL import Image, ImageChops

                            prompt = "a lantern bearer under a stone arch, side-view gothic pixel art --raw --seed 4291 --n 1 --lora gothic-8-bit-pixel-art:0.75"
                            cli_out = home / "cli-output"
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "dreambot",
                                    "imagine",
                                    "--verbose",
                                    "--no-open",
                                    prompt,
                                ],
                                check=True,
                                env={
                                    **os.environ,
                                    "DREAMBOT_HOME": str(home),
                                    "DREAMBOT_OUTPUT_DIR": str(cli_out),
                                },
                            )
                        result = await post("/api/imagine", json={"prompt": prompt, "attachments": attached})
                        route = "/api/jobs/" + result["jobs"][0]["id"]
                        async with asyncio.timeout(420):
                            while True:
                                job = (await client.get(route)).json()["job"]
                                if job["status"] in ("done", "failed", "cancelled"):
                                    break
                                await asyncio.sleep(0.5)
                        if job["status"] != "done":
                            raise RuntimeError(job)
                        if label in ("reference", "lookbook") and not job.get("style", {}).get("sources"):
                            raise ValueError("Missing style sources in completed job")
                        result = await client.get(job["images"][0]["url"])
                        result.raise_for_status()
                        (dest / f"{label}.png").write_bytes(result.content)
                        if label == "adapter":
                            if (
                                job["loras"] != [{"name": "gothic-8-bit-pixel-art", "scale": 0.75}]
                                or job["model"] != MODEL
                            ):
                                raise ValueError("Web planner selected unexpected LoRA or base")
                            cli_images = list(cli_out.rglob("*.png"))
                            from json import loads

                            cli_image = next(
                                Image.open(p) for p in cli_images if "dreambot" in Image.open(p).info
                            )
                            meta = loads(cli_image.info["dreambot"])
                            if (
                                "gothic8plus" not in meta["prompt"]
                                or meta["seed"] != 4291
                                or not meta["loras"]
                                or meta["loras"][0]["scale"] != 0.75
                            ):
                                raise ValueError("CLI image metadata mismatch")
                            if ImageChops.difference(
                                cli_image.convert("RGB"), Image.open(dest / "adapter.png").convert("RGB")
                            ).getbbox():
                                raise ValueError("CLI and web output pixels differ")
                            write(dest / "cli.json", meta)
                        write(dest / f"{label}.json", job)
                        items.append((label, dest / f"{label}.png"))
                    if mode == "styles":
                        sheet(items, ROOT / "evaluation/comparisons/style-references.png", 3, 280, 280)
            finally:
                web.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["styles", "adapter"])
    asyncio.run(run(p.parse_args().mode))
