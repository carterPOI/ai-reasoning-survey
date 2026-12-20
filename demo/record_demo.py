# -*- coding: utf-8 -*-
"""把 demo/index.html 的动画按确定性时间轴逐帧截屏，再用 ffmpeg 合成 1 分钟视频。

做法：页面里所有动画由 window.render(t) 驱动（不依赖真实时间），
因此可以逐帧"摆拍"，帧率稳定、不会掉帧。
"""
import os
import shutil
import subprocess
import sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, 'demo')
FRAMES = os.path.join(DEMO, 'frames')
DURATION = 58.0
FPS = 10


def record():
    if os.path.isdir(FRAMES):
        shutil.rmtree(FRAMES)
    os.makedirs(FRAMES)
    url = 'file://' + os.path.join(DEMO, 'index.html')
    n = int(DURATION * FPS)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        page.goto(url)
        page.wait_for_timeout(500)
        for i in range(n):
            t = i / FPS
            page.evaluate(f'window.render({t})')
            page.wait_for_timeout(30)
            page.screenshot(path=os.path.join(FRAMES, f'f{i:04d}.png'))
            if i % 100 == 0:
                print(f'  frame {i}/{n}', flush=True)
        # 论文用的静帧
        figs = os.path.join(ROOT, 'paper', 'figures')
        page.evaluate('window.render(3)')
        page.wait_for_timeout(400)
        page.screenshot(path=os.path.join(figs, 'fig8_demo_cover.png'))
        page.evaluate('window.render(45)')
        page.wait_for_timeout(400)
        page.screenshot(path=os.path.join(figs, 'fig9_demo_rag.png'))
        browser.close()


def encode():
    out = os.path.join(DEMO, 'demo-1min.mp4')
    cmd = ['ffmpeg', '-y', '-framerate', str(FPS),
           '-i', os.path.join(FRAMES, 'f%04d.png'),
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
           '-movflags', '+faststart', out]
    subprocess.run(cmd, check=True, capture_output=True)
    print('video ->', out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    record()
    encode()
